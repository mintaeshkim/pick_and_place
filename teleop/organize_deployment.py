"""Copy deployment sessions into a portable policy/cohort bundle and build an offline report."""

import argparse
import csv
import hashlib
import html
import json
import shutil
import statistics
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
POLICIES = {870000: ('870k_97pct_sim', 97), 820000: ('820k_92pct_sim', 92),
            800000: ('800k_87pct_sim', 87)}
HOME = [0, -43, 38, 55, 0, 30]


def esc(value):
    return html.escape(str(value), quote=True)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def csv_write(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, fraction):
    return sorted(values)[max(0, min(len(values)-1, round((len(values)-1)*fraction)))] if values else None


def fmt(value):
    return 'â€”' if value is None else f'{value:.2f}'


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{esc(x)}</th>' for x in headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def build(repo, output, completed_only=False):
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((repo / 'teleop/collection_config.json').read_text())
    calibration_path = repo / 'teleop/calibration/robots/so_follower' / (config['follower_id']+'.json')
    active = json.loads(calibration_path.read_text())
    active_hash = fingerprint(active)
    sessions, tracking_rows, checksums, issues = [], [], [], []
    fields = ['step', 'elapsed_s', *['measured_'+n for n in JOINTS],
              *['target_'+n for n in JOINTS], *['next_read_error_'+n for n in JOINTS],
              'read_ms', 'inference_ms', 'send_ms', 'wrist_age_ms', 'external_age_ms']
    for source_root in [repo/'runs/hardware', repo/'data/deployment']:
        if not source_root.exists():
            continue
        for path in sorted(source_root.rglob('session.json')):
            data = json.loads(path.read_text())
            step = data.get('policy', {}).get('training_step')
            if step not in POLICIES:
                continue
            if completed_only and not (
                data.get('status') == 'completed'
                and data.get('mode') == 'execute'
                and data.get('completed_steps', 0) > 0
            ):
                continue
            md = data.get('metadata', {})
            calibration = md.get('robot', {}).get('calibration', {})
            same_cal = fingerprint(calibration) == active_hash
            cohort = 'current_calibration' if same_cal else 'historical_calibration'
            relative = path.parent.relative_to(repo).as_posix()
            session_id = relative.replace('/', '__')
            dest = output/'policies'/POLICIES[step][0]/cohort/session_id
            dest.mkdir(parents=True, exist_ok=True)
            # Original source files are copied byte-for-byte, never moved or rewritten.
            for src in sorted(path.parent.iterdir()):
                if not src.is_file():
                    continue
                target = dest/src.name
                shutil.copy2(src, target)
                sha = digest(src)
                assert digest(target) == sha
                checksums.append({'source':src.relative_to(repo).as_posix(),
                                  'bundle_path':target.relative_to(output).as_posix(),
                                  'sha256':sha,'bytes':src.stat().st_size})
            stage = path.parent.parent/'result.json'
            if stage.is_file():
                target = dest/'stage_result.json'
                shutil.copy2(stage,target)
                assert digest(stage) == digest(target)
                checksums.append({'source':stage.relative_to(repo).as_posix(),
                                  'bundle_path':target.relative_to(output).as_posix(),
                                  'sha256':digest(stage),'bytes':stage.stat().st_size})
            log = path.parent/'steps.jsonl'
            raw_rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
            # Some older runners append a terminal error event without feedback.
            # Keep it in the copied raw log, but not in completed-tick metrics.
            rows = [row for row in raw_rows if 'error' not in row]
            if len(rows) != data.get('completed_steps', 0):
                issues.append(f'{relative}: {len(rows)} logged rows vs {data.get("completed_steps")} reported steps')
            errors = [[] for _ in JOINTS]
            exported = []
            origin = rows[0]['read_start_ns'] if rows else None
            for i, row in enumerate(rows):
                out = {'step':row['step'],'elapsed_s':(row['read_start_ns']-origin)/1e9}
                for j,n in enumerate(JOINTS):
                    out['measured_'+n] = row['measured'][j]
                    if 'sent' in row:
                        out['target_'+n] = row['sent'][j]
                    if i and 'sent' in rows[i-1]:
                        value = row['measured'][j]-rows[i-1]['sent'][j]
                        errors[j].append(abs(value))
                        out['next_read_error_'+n] = value
                for operation in ['read','inference','send']:
                    if operation+'_end_ns' in row:
                        out[operation+'_ms'] = (row[operation+'_end_ns']-row[operation+'_start_ns'])/1e6
                for view in ['wrist','external']:
                    out[view+'_age_ms'] = row.get('frames',{}).get(view,{}).get('age_at_command_ms')
                exported.append(out)
            if exported:
                csv_write(dest/'policy_steps.csv',exported,fields)
            sent = sum('sent' in row for row in rows)
            policy_commands = data.get('policy_commands_sent', sent)
            created = data.get('created_at_utc')
            local = datetime.fromisoformat(created).astimezone(ZoneInfo('America/Los_Angeles')).isoformat() if created else ''
            folder = dest.relative_to(output).as_posix()
            initial = data.get('initial_measured')
            item = {
                'session_id':session_id,'policy_step':step,'simulation_placement_percent':POLICIES[step][1],
                'cohort':cohort,'source_directory':relative,'bundle_directory':folder,
                'created_at_utc':created,'created_at_los_angeles':local,
                'mode':data.get('mode'),'status':data.get('status'),
                'planned_policy_steps':data.get('planned_steps'),'completed_policy_steps':data.get('completed_steps',0),
                'nominal_policy_duration_s':len(rows)/data.get('requested_hz',25),
                'policy_commands_sent':policy_commands,'homing_commands_sent':data.get('homing',{}).get('commands_sent',0),
                'total_commands_sent':data.get('commands_sent',0),'read_hz':data.get('read_hz'),
                'inference_median_ms':data.get('inference_ms',{}).get('median'),
                'wrist_max_age_ms':data.get('frames',{}).get('wrist',{}).get('age_max_ms'),
                'external_max_age_ms':data.get('frames',{}).get('external',{}).get('age_max_ms'),
                'calibration_sha256':fingerprint(calibration),'wrist_roll_homing_offset':calibration.get('wrist_roll',{}).get('homing_offset'),
                'max_initial_arm_error_from_home_deg':max(abs(a-b) for a,b in zip(initial[:5],HOME[:5])) if initial else None,
                'error':data.get('error'),'grasp_success':'unlabelled',
                'initial_measured':initial,'tracking':{},
            }
            for n, values in zip(JOINTS,errors):
                stats = {'sample_count':len(values),'median_abs_error':statistics.median(values) if values else None,
                         'p95_abs_error':percentile(values,.95),'max_abs_error':max(values) if values else None}
                item['tracking'][n] = stats
                tracking_rows.append({'session_id':session_id,'policy_step':step,'cohort':cohort,
                                      'joint':n,'units':'opening_points_0_100' if n=='gripper' else 'degrees',**stats})
            sessions.append(item)
    sessions.sort(key=lambda r:r['created_at_utc'] or '')
    if not sessions:
        raise ValueError('No deployment sessions found')
    index_fields = [k for k in sessions[0] if k not in ('tracking','initial_measured')]
    csv_write(output/'sessions.csv',sessions,index_fields)
    csv_write(output/'tracking.csv',tracking_rows,list(tracking_rows[0]))
    csv_write(output/'source_checksums.csv',checksums,['source','bundle_path','sha256','bytes'])
    labels_path = output/'outcome_labels.csv'
    labels = {}
    if labels_path.exists():
        with labels_path.open(encoding='utf-8-sig',newline='') as stream:
            labels = {r['session_id']:r for r in csv.DictReader(stream)}
    label_rows = [labels.get(s['session_id'],{'session_id':s['session_id'],'policy_step':s['policy_step'],
                  'cohort':s['cohort'],'grasp_success':'unlabelled','notes':''})
                  for s in sessions if s['mode']=='execute' and s['completed_policy_steps']]
    csv_write(labels_path,label_rows,['session_id','policy_step','cohort','grasp_success','notes'])
    settings = output/'lab_settings'
    settings.mkdir(exist_ok=True)
    shutil.copy2(calibration_path,settings/calibration_path.name)
    shutil.copy2(repo/'teleop/collection_config.json',settings/'collection_config.json')
    reference = repo/'data/deployment/sim_home_wrist_external.png'
    if reference.exists():
        shutil.copy2(reference,output/'simulation_reference.png')
    manifest = {'status':'hardware_outcomes_unlabelled','completed_execute_only':completed_only,
                'active_calibration_sha256':active_hash,
                'notes':['Simulation placement rates are model labels, not measured hardware success.',
                         'Current and historical calibration cohorts must be compared separately.',
                         'Nominal policy duration counts policy ticks, excluding homing.',
                         'Tracking compares measured feedback to the prior sent policy target; it is not a full dynamic model.',
                         'Saved RGB images are startup previews, not videos or final placement evidence.'],
                'validation_issues':issues,'sessions':sessions}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    aggregates, sections = [], []
    for step,(name,rate) in POLICIES.items():
        group = [s for s in sessions if s['policy_step']==step]
        panels = []
        for cohort in ['current_calibration','historical_calibration']:
            subset = [s for s in group if s['cohort']==cohort]
            motion = [s for s in subset if s['mode']=='execute']
            counts = Counter(s['status'] for s in motion)
            aggregates.append([f'{step//1000}k ({rate}% sim)',cohort,len(motion),counts['completed'],
                               counts['failed'],counts['interrupted'],len([s for s in subset if s['mode']!='execute'])])
            if not subset:
                panels.append(f'<h3>{esc(cohort.replace("_"," ").title())}</h3><p class="notice">No recordings found for this policy and calibration cohort.</p>')
                continue
            rows = []
            for s in subset:
                url = s['bundle_directory']
                links = [f'<a href="{esc(url)}/session.json">Session JSON</a>']
                for file,label in [('steps.jsonl','Raw steps'),('policy_steps.csv','Step CSV'),
                                   ('wrist_actor.png','Wrist preview'),('external_actor.png','External preview')]:
                    if (output/url/file).exists():
                        links.append(f'<a href="{esc(url)}/{file}">{label}</a>')
                rows.append([esc(s['source_directory'].split('/')[-1]),esc(s['created_at_los_angeles']),
                             esc(s['mode']),f'<b class="{esc(s["status"])}">{esc(s["status"])}</b>',
                             f'{s["completed_policy_steps"]}/{s["planned_policy_steps"]}',
                             fmt(s['nominal_policy_duration_s']),fmt(s['read_hz']),
                             f'{s["homing_commands_sent"]} / {s["policy_commands_sent"]}',
                             '<br>'.join(links)+(f'<p class="error">{esc(s["error"])}</p>' if s['error'] else '')])
            panels.append(f'<h3>{esc(cohort.replace("_"," ").title())}</h3>'+table(
                ['Session','Local time (Los Angeles)','Mode','Status','Policy ticks','Policy seconds','Read Hz','Home / policy targets','Files / error'],rows))
        preview = max((s for s in group if s['status']=='completed' and s['mode']=='execute'),
                      key=lambda s:(s['cohort']=='current_calibration',s['created_at_utc']),default=None)
        images = ''
        if preview:
            images = '<div class="previews">'+''.join(
                f'<figure><img src="{esc(preview["bundle_directory"])}/{view}_actor.png" alt="{view} startup RGB"><figcaption>{view.title()} actor input Â· startup only</figcaption></figure>'
                for view in ['wrist','external'] if (output/preview['bundle_directory']/f'{view}_actor.png').exists())+'</div>'
        sections.append(f'<section id="policy-{step}"><h2>{step//1000}k actor <span>{rate}% simulation placement</span></h2>{images}'+''.join(panels)+'</section>')
    current = [s for s in sessions if s['cohort']=='current_calibration']
    body = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SO-101 Â· Three-policy deployment review</title><style>
*{{box-sizing:border-box}}body{{background:#f1f5f9;color:#182438;font:14px/1.6 system-ui;margin:0}}main{{max-width:1450px;margin:auto;padding:32px 22px}}
header{{background:#14263f;color:white;padding:32px;border-radius:16px}}h1{{font-size:34px;margin:8px 0}}header p{{max-width:950px}}h2{{font-size:23px;margin:0 0 16px}}h2 span{{font-size:13px;color:#64748b;margin-left:10px}}h3{{font-size:17px;margin:24px 0 12px}}
section{{background:white;padding:26px;border:1px solid #dce4ef;border-radius:14px;margin-top:22px}}.notice{{background:#fff5e0;border-left:4px solid #c47912;padding:16px}}.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin-top:20px}}.stat{{background:white;padding:20px;border-radius:12px}}.stat strong{{display:block;font-size:28px}}
.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:12px}}td,th{{padding:11px;text-align:left;vertical-align:top;border-bottom:1px solid #e2e8f0}}th{{background:#edf2f8}}a{{color:#1d4ed8;overflow-wrap:anywhere}}header a{{color:#b5ddff}}.completed{{color:#14734d}}.failed,.interrupted,.error{{color:#a04b13}}.error{{font-size:11px;max-width:380px}}.previews{{display:flex;gap:20px;flex-wrap:wrap}}figure{{margin:0;background:#f1f5f9;border:1px solid #e2e8f0;border-radius:8px;padding:10px}}img{{width:320px;max-width:100%;image-rendering:auto}}figcaption{{font-size:12px;color:#64748b}}code{{background:#edf2f8;padding:2px 5px}}li{{margin:6px 0}}
@media(max-width:700px){{.stats{{grid-template-columns:1fr}}main{{padding:16px 10px}}section,header{{padding:18px}}h1{{font-size:27px}}}}
</style></head><body><main><header><p>SO-101 Â· Hardware deployment recordings</p><h1>Three-policy deployment review</h1>
<p>870k / 820k / 800k actors Â· local times in America/Los_Angeles Â· full source logs preserved in this portable bundle.</p>
<p><a href="#policy-870000">870k / 97% sim</a> Â· <a href="#policy-820000">820k / 92% sim</a> Â· <a href="#policy-800000">800k / 87% sim</a></p></header>
<div class="stats"><div class="stat"><strong>{len(sessions)}</strong>{'completed policy trials; checks and stopped runs excluded' if completed_only else 'sessions including checks and aborted starts'}</div><div class="stat"><strong>{len(current)}</strong>sessions matching current repository calibration</div><div class="stat"><strong>Unlabelled</strong>hardware grasp / placement outcomes</div></div>
<section class="notice"><h2>Read before comparing</h2><p>The 800k recordings found are historical and use the older calibration. No 800k session matching the current calibration was found. The current 870k and 820k trials use the newly recalibrated follower.</p><p><b>Completed means the command loop finished, not that a grasp or placement succeeded.</b> The 97%, 92% and 87% labels are simulation scores. Thirty-second runs exceed the shipped actorsâ€™ usual ten-second episode horizon. Starting poses, scenes and calibration cohorts differ, so these are not controlled hardware success-rate estimates.</p></section>
<section><h2>Inventory by policy and calibration</h2>{table(['Policy','Calibration cohort','Execute attempts','Completed','Failed','Interrupted','Read-only checks'],[[esc(v) for v in row] for row in aggregates])}</section>
<section><h2>Summary files and labels</h2><ul><li><a href="sessions.csv">sessions.csv</a> â€” times, modes, statuses, homing/policy counts, timing and calibration cohorts</li><li><a href="tracking.csv">tracking.csv</a> â€” next-read error per joint (degrees; gripper in 0â€“100 points)</li><li><a href="outcome_labels.csv">outcome_labels.csv</a> â€” fill success/failure/uncertain and notes from observed trials; currently unlabelled</li><li><a href="source_checksums.csv">source_checksums.csv</a> â€” SHA-256 hashes for byte-for-byte source copies</li><li><a href="manifest.json">manifest.json</a> â€” complete machine-readable inventory</li></ul><p>Each copied session also has a readable <code>policy_steps.csv</code> where raw policy rows exist. Homing targets are counted separately and excluded from policy tracking metrics. First-step tracking errors are left blank because no preceding policy target exists.</p><p>Images are startup previews, not continuous recordings or final placement evidence. Original source folders were not modified. Re-running the organizer preserves existing outcome labels by session ID.</p></section>
{''.join(sections)}<section><h2>Validation and reproduction</h2><p>{len(checksums)} copied source files verified by SHA-256. Policy-row count discrepancies: {len(issues)}.</p><p>Rebuild: <code>python teleop/organize_deployment.py --output runs/deployment_review_20261124{' --completed-only' if completed_only else ''}</code>. No robot connections or movement.</p></section>
</main></body></html>'''
    (output/'index.html').write_text(body,encoding='utf-8')
    (output/'START_HERE.txt').write_text(
        'Open index.html for the three-policy deployment report.\n'
        'policies/ contains copied raw logs, previews and derived step CSVs, grouped by policy and calibration cohort.\n'
        'Completed sessions are not labelled as hardware successes. See outcome_labels.csv.\n'
        'Use manifest.json to check whether this bundle contains completed execute-mode trials only.\n'
        'The 800k sessions are historical; no current-calibration 800k trial was found.\n',encoding='utf-8')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for path in sorted(output.rglob('*')):
            if path.is_file():
                bundle.write(path,Path(output.name)/path.relative_to(output))
    print(json.dumps({'report':str(output/'index.html'),'archive':str(archive),'sessions':len(sessions),
                      'current_calibration_sessions':len(current),'verified_source_files':len(checksums),
                      'validation_issues':issues},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--completed-only',action='store_true',
                        help='include only completed execute-mode policy trials with recorded ticks')
    args = parser.parse_args()
    build(Path(__file__).resolve().parents[1],args.output.resolve(),args.completed_only)
