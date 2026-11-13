"""RGB stream profiles for the RealSense SDK."""

RGB_PROFILES = {
    "usb3": (1280, 720, 30),
    "usb2": (640, 480, 30),
    "usb2-lowres": (424, 240, 30),
}


def find_rgb_stream(rs, device, settings):
    width, height, fps = settings
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if (
                profile.stream_type() == rs.stream.color
                and profile.format() == rs.format.rgb8
                and profile.fps() == fps
                and profile.is_video_stream_profile()
            ):
                video = profile.as_video_stream_profile()
                if (video.width(), video.height()) == (width, height):
                    return sensor, video
    raise ValueError(f"unsupported RGB8 profile: {settings}")


def intrinsic(profile):
    value = profile.get_intrinsics()
    return {key: getattr(value, key) for key in ("width", "height", "fx", "fy", "ppx", "ppy")} | {
        "distortion_model": str(value.model),
        "coefficients": list(value.coeffs),
    }
