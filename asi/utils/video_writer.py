import subprocess
import shlex
import numpy as np

class FFmpegVideoWriter:
    def __init__(
        self,
        path,
        width,
        height,
        fps=30,
        pix_fmt="rgb24",
        codec="libx264",
        bitrate=None,
        overwrite=True,
    ):
        path = str(path) # convert Path to string
        
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.pix_fmt = pix_fmt
        self.codec = codec
        self.bitrate = bitrate

        cmd = [
            "ffmpeg",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", pix_fmt,
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-an",
            "-vcodec", codec,
        ]
        if bitrate:
            cmd += ["-b:v", str(bitrate)]
        if overwrite:
            cmd.append("-y")
        cmd.append(path)

        print("[FFmpegVideoWriter] Running:", shlex.join(cmd))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write_frame(self, frame: np.ndarray):
        """Write a single frame (H x W x 3 uint8)."""
        assert frame.shape == (self.height, self.width, 3)
        assert frame.dtype == np.uint8
        self.proc.stdin.write(frame.tobytes())

    def write_batch(self, frames: np.ndarray):
        """Write a batch of frames (N x H x W x 3 uint8)."""
        assert frames.ndim == 4 and frames.shape[1:] == (self.height, self.width, 3)
        assert frames.dtype == np.uint8
        # Write all frames contiguously
        self.proc.stdin.write(frames.tobytes())

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()
        print("[FFmpegVideoWriter] Finished writing", self.path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

