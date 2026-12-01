"""Edit this file to register server-connected cameras.

Use an integer source for a USB/webcam device (0, 1, ...), or a string
for a video file path / RTSP URL. Network streams must be reachable from
the machine running Flask. Only one server-side source is active at a time;
the browser-camera path remains available separately. Set direction to North/South/East/West for one approach, or Intersection for a full-junction camera that uses image-centred quadrant zones.
"""

CAMERAS = [
    {
        "id": "local_webcam",
        "name": "Local USB Webcam",
        "source": 0,
        "direction": "Intersection",
    },

]

ACTIVE_CAMERA_ID = "local_webcam"
