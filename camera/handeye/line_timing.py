"""Uniformly slow a ROS joint trajectory while preserving its interpolated path."""
import math

def slow_trajectory(trajectory, speed):
    if not math.isfinite(speed) or not 0 < speed <= 1:
        raise ValueError("Invalid trajectory speed scale")
    last = -1
    for pt in trajectory.points:
        duration = pt.time_from_start
        raw_ns = duration.sec * 1_000_000_000 + duration.nanosec
        if raw_ns <= last:
            raise ValueError("Invalid trajectory timestamps")
        last = raw_ns
        duration.sec, duration.nanosec = divmod(round(raw_ns / speed), 1_000_000_000)
        pt.velocities = [v * speed for v in pt.velocities]
        pt.accelerations = [a * speed**2 for a in pt.accelerations]
