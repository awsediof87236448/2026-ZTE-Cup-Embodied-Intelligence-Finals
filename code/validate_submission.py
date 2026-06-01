"""
Validate generated submission directories.
"""
import argparse
import os
import sys

import cv2
import pandas as pd


REQUIRED_FILES = ("action.txt", "joint.txt", "instruction.txt", "video.mp4")
STATE_ACTION_ROWS = 51
VIDEO_FRAMES = 50


def validate(submission_dir, test_dir):
    expected = {
        name for name in os.listdir(test_dir)
        if os.path.isdir(os.path.join(test_dir, name))
    }
    actual = {
        name for name in os.listdir(submission_dir)
        if os.path.isdir(os.path.join(submission_dir, name))
    }

    errors = []
    for name in sorted(expected - actual):
        errors.append(f"missing trajectory directory: {name}")
    for name in sorted(actual - expected):
        errors.append(f"unexpected trajectory directory: {name}")

    for name in sorted(expected & actual):
        traj_dir = os.path.join(submission_dir, name)
        for fname in REQUIRED_FILES:
            path = os.path.join(traj_dir, fname)
            if not os.path.exists(path):
                errors.append(f"{name}: missing {fname}")

        action_path = os.path.join(traj_dir, "action.txt")
        joint_path = os.path.join(traj_dir, "joint.txt")
        video_path = os.path.join(traj_dir, "video.mp4")
        if os.path.exists(action_path):
            action = pd.read_csv(action_path)
            if action.shape != (STATE_ACTION_ROWS, 27):
                errors.append(f"{name}: action.txt shape {action.shape}, expected ({STATE_ACTION_ROWS}, 27)")
        if os.path.exists(joint_path):
            joint = pd.read_csv(joint_path)
            if joint.shape != (STATE_ACTION_ROWS, 27):
                errors.append(f"{name}: joint.txt shape {joint.shape}, expected ({STATE_ACTION_ROWS}, 27)")
        if os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if frame_count != VIDEO_FRAMES:
                errors.append(f"{name}: video has {frame_count} frames, expected {VIDEO_FRAMES}")
            if (width, height) != (1280, 720):
                errors.append(f"{name}: video size {(width, height)}, expected (1280, 720)")

    return errors


def main():
    parser = argparse.ArgumentParser(description="Validate a generated submission directory")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--test_dir", default=os.path.join(os.path.dirname(__file__), "..", "release", "test"))
    args = parser.parse_args()

    errors = validate(args.submission, args.test_dir)
    if errors:
        print("FAILED")
        for error in errors:
            print(f"- {error}")
        return 1

    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
