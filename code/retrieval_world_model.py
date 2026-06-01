"""
Retrieval world-model baseline.

This module builds an index over train trajectories and predicts each test
trajectory by copying the most similar future segment from the training set.
It is deliberately lightweight: it needs only the provided release data and can
generate a complete submission with action.txt, joint.txt and video.mp4.
"""
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from config import ACTION_DIM, HISTORY_FRAMES, PREDICT_FRAMES
from dataset import get_trajectory_dirs, load_trajectory


CONTINUOUS_DIMS = 14
STATE_ACTION_ROWS = PREDICT_FRAMES + 1


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def instruction_similarity(a: str, b: str) -> float:
    ta = _tokens(a)
    tb = _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def read_video_frames(
    video_path: str,
    start: int = 0,
    count: Optional[int] = None,
    resize_to: Optional[Tuple[int, int]] = None,
) -> List[np.ndarray]:
    """Read frames as RGB uint8 arrays. resize_to is (width, height)."""
    if not os.path.exists(video_path):
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    frames: List[np.ndarray] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start))
        while True:
            if count is not None and len(frames) >= count:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if resize_to is not None:
                frame = cv2.resize(frame, resize_to, interpolation=cv2.INTER_AREA)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    finally:
        cap.release()

    return frames


def write_video(frames: Sequence[np.ndarray], output_path: str, fps: float = 10.0) -> None:
    """Write RGB uint8 frames to an mp4 file."""
    if not frames:
        raise ValueError("Cannot write an empty video")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    first = np.asarray(frames[0])
    height, width = first.shape[:2]

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output_path}")

    try:
        for frame in frames:
            arr = np.asarray(frame)
            if arr.shape[:2] != (height, width):
                arr = cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def pad_or_trim_frames(frames: List[np.ndarray], count: int) -> List[np.ndarray]:
    if not frames:
        raise ValueError("Cannot pad an empty frame list")
    if len(frames) >= count:
        return frames[:count]
    last = frames[-1]
    return frames + [last.copy() for _ in range(count - len(frames))]


def frame_thumbnail(frame: np.ndarray, size: Tuple[int, int] = (96, 54)) -> np.ndarray:
    """Return a normalized RGB thumbnail for visual matching."""
    thumb = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    return thumb.reshape(-1) / 255.0


def color_match_frames(frames: List[np.ndarray], reference: np.ndarray) -> List[np.ndarray]:
    """Match sequence-level RGB mean/std to the reference frame."""
    if not frames:
        return frames

    ref = reference.astype(np.float32)
    ref_mean = ref.reshape(-1, 3).mean(axis=0)
    ref_std = ref.reshape(-1, 3).std(axis=0)

    stack = np.concatenate([f.reshape(-1, 3) for f in frames], axis=0).astype(np.float32)
    src_mean = stack.mean(axis=0)
    src_std = np.maximum(stack.std(axis=0), 1.0)

    matched = []
    for frame in frames:
        arr = frame.astype(np.float32)
        arr = (arr - src_mean) / src_std * ref_std + ref_mean
        matched.append(np.clip(arr, 0, 255).astype(np.uint8))
    return matched


def pad_state_rows(values: np.ndarray, rows: int = STATE_ACTION_ROWS) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] >= rows:
        return values[:rows].copy()
    if values.shape[0] == 0:
        raise ValueError("Cannot pad empty state/action sequence")

    padded = [values.copy()]
    current = values[-1].copy()
    step = np.zeros(values.shape[1], dtype=np.float32)
    if values.shape[0] >= 2:
        step[:CONTINUOUS_DIMS] = values[-1, :CONTINUOUS_DIMS] - values[-2, :CONTINUOUS_DIMS]
    for _ in range(rows - values.shape[0]):
        current = current + step
        padded.append(current[None, :])
    return np.concatenate(padded, axis=0).astype(np.float32)


@dataclass
class RetrievalCandidate:
    traj_dir: str
    start: int
    task_id: int
    instruction: str
    hist_last_joint: np.ndarray
    hist_last_action: np.ndarray
    future_joint: np.ndarray
    future_action: np.ndarray

    @property
    def video_path(self) -> str:
        return os.path.join(self.traj_dir, "video.mp4")


class RetrievalWorldModel:
    """Nearest-neighbor trajectory model over the provided training data."""

    def __init__(
        self,
        stride: int = 1,
        top_k: int = 3,
        same_task_only: bool = True,
        instruction_weight: float = 0.05,
        blend_frames: int = 3,
        feature_mode: str = "last8_aug",
        visual_weight: float = 0.12,
        visual_pool: int = 64,
        color_match: bool = True,
        high_confidence_mse: float = 0.2,
    ):
        self.stride = stride
        self.top_k = max(1, top_k)
        self.same_task_only = same_task_only
        self.instruction_weight = instruction_weight
        self.blend_frames = max(0, blend_frames)
        self.feature_mode = feature_mode
        self.visual_weight = max(0.0, visual_weight)
        self.visual_pool = max(self.top_k, visual_pool)
        self.color_match = color_match
        self.high_confidence_mse = high_confidence_mse

        self.candidates: List[RetrievalCandidate] = []
        self.features: Optional[np.ndarray] = None
        self.raw_features: Optional[np.ndarray] = None
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.action_min: Optional[np.ndarray] = None
        self.action_max: Optional[np.ndarray] = None
        self.joint_min: Optional[np.ndarray] = None
        self.joint_max: Optional[np.ndarray] = None

    def build(self) -> "RetrievalWorldModel":
        train_dirs = get_trajectory_dirs(split="train")
        features: List[np.ndarray] = []
        raw_features: List[np.ndarray] = []
        all_actions: List[np.ndarray] = []
        all_joints: List[np.ndarray] = []

        total_needed = HISTORY_FRAMES + PREDICT_FRAMES
        for traj_dir in tqdm(train_dirs, desc="Building retrieval index"):
            data = load_trajectory(traj_dir, load_video=False)
            joint = data["joint"]
            action = data["action"]
            if len(joint) < total_needed or len(action) < total_needed:
                continue

            all_actions.append(action)
            all_joints.append(joint)

            max_start = len(joint) - total_needed
            for start in range(0, max_start + 1, self.stride):
                hist_joint = joint[start:start + HISTORY_FRAMES]
                hist_action = action[start:start + HISTORY_FRAMES]
                future_start = start + HISTORY_FRAMES
                future_end = future_start + STATE_ACTION_ROWS

                self.candidates.append(
                    RetrievalCandidate(
                        traj_dir=traj_dir,
                        start=start,
                        task_id=data["task_id"],
                        instruction=data["instruction"],
                        hist_last_joint=hist_joint[-1].copy(),
                        hist_last_action=hist_action[-1].copy(),
                        future_joint=pad_state_rows(joint[future_start:future_end]),
                        future_action=pad_state_rows(action[future_start:future_end]),
                    )
                )
                features.append(self._make_feature(hist_joint, hist_action))
                raw_features.append(self._make_raw_feature(hist_joint, hist_action))

        if not features:
            raise RuntimeError("No valid training windows found for retrieval model")

        feature_matrix = np.stack(features).astype(np.float32)
        self.feature_mean = feature_matrix.mean(axis=0, keepdims=True)
        self.feature_std = feature_matrix.std(axis=0, keepdims=True)
        self.feature_std = np.maximum(self.feature_std, 1e-6)
        self.features = (feature_matrix - self.feature_mean) / self.feature_std
        self.raw_features = np.stack(raw_features).astype(np.float32)

        action_cat = np.concatenate(all_actions, axis=0)
        joint_cat = np.concatenate(all_joints, axis=0)
        self.action_min = action_cat.min(axis=0)
        self.action_max = action_cat.max(axis=0)
        self.joint_min = joint_cat.min(axis=0)
        self.joint_max = joint_cat.max(axis=0)
        return self

    def predict(self, traj_dir: str) -> Dict[str, object]:
        if self.features is None:
            self.build()

        data = load_trajectory(traj_dir, load_video=False)
        hist_joint = data["joint"][:HISTORY_FRAMES]
        hist_action = data["action"][:HISTORY_FRAMES]
        query = self._standardize(self._make_feature(hist_joint, hist_action))

        candidate_indices = self._candidate_indices(data["task_id"])
        candidate_features = self.features[candidate_indices]
        scores = ((candidate_features - query) ** 2).mean(axis=1)

        high_conf_local, high_conf_score = self._high_confidence_match(
            hist_joint, hist_action, candidate_indices
        )

        if self.instruction_weight > 0:
            penalties = np.array([
                1.0 - instruction_similarity(data["instruction"], self.candidates[i].instruction)
                for i in candidate_indices
            ], dtype=np.float32)
            scores = scores + penalties * self.instruction_weight

        if high_conf_local is not None:
            top_indices = np.array([candidate_indices[high_conf_local]])
            top_scores = np.array([high_conf_score], dtype=np.float32)
        else:
            order = self._rank_candidates(traj_dir, candidate_indices, scores)
            top_local = order[:self.top_k]
            top_indices = candidate_indices[top_local]
            top_scores = scores[top_local]

        aligned_actions = []
        aligned_joints = []
        for idx in top_indices:
            action, joint = self._align_candidate(self.candidates[idx], hist_action, hist_joint)
            aligned_actions.append(action)
            aligned_joints.append(joint)

        weights = self._weights(top_scores)
        pred_action = np.zeros((STATE_ACTION_ROWS, ACTION_DIM), dtype=np.float32)
        pred_joint = np.zeros((STATE_ACTION_ROWS, ACTION_DIM), dtype=np.float32)
        for weight, action, joint in zip(weights, aligned_actions, aligned_joints):
            pred_action += weight * action
            pred_joint += weight * joint

        best = self.candidates[int(top_indices[0])]
        pred_action[:, CONTINUOUS_DIMS:] = aligned_actions[0][:, CONTINUOUS_DIMS:]
        pred_joint[:, CONTINUOUS_DIMS:] = aligned_joints[0][:, CONTINUOUS_DIMS:]

        pred_action = self._clip(pred_action, self.action_min, self.action_max)
        pred_joint = self._clip(pred_joint, self.joint_min, self.joint_max)
        frames = self._predict_video(traj_dir, best)

        return {
            "actions": pred_action,
            "joints": pred_joint,
            "frames": frames,
            "match_dir": best.traj_dir,
            "match_start": best.start,
            "match_score": float(top_scores[0]),
            "high_confidence": high_conf_local is not None,
            "top_matches": [
                {
                    "traj_dir": self.candidates[int(i)].traj_dir,
                    "start": int(self.candidates[int(i)].start),
                    "score": float(s),
                }
                for i, s in zip(top_indices, top_scores)
            ],
        }

    def _make_feature(self, hist_joint: np.ndarray, hist_action: np.ndarray) -> np.ndarray:
        x = np.concatenate([hist_joint, hist_action], axis=-1).astype(np.float32)
        if self.feature_mode == "flat":
            return x.reshape(-1)
        if self.feature_mode == "last8_aug":
            velocity = np.diff(x, axis=0)
            return np.concatenate([
                x[-8:].reshape(-1),
                x[-1] * 3.0,
                (x[-1] - x[0]) * 1.5,
                velocity[-5:].reshape(-1),
            ]).astype(np.float32)
        if self.feature_mode == "aug":
            velocity = np.diff(x, axis=0)
            return np.concatenate([
                x.reshape(-1),
                x[-1] * 2.0,
                (x[-1] - x[0]) * 1.5,
                velocity[-3:].reshape(-1),
            ]).astype(np.float32)
        raise ValueError(f"Unknown feature mode: {self.feature_mode}")

    def _make_raw_feature(self, hist_joint: np.ndarray, hist_action: np.ndarray) -> np.ndarray:
        return np.concatenate([hist_joint, hist_action], axis=-1).reshape(-1).astype(np.float32)

    def _standardize(self, feature: np.ndarray) -> np.ndarray:
        return (feature.reshape(1, -1) - self.feature_mean) / self.feature_std

    def _high_confidence_match(
        self,
        hist_joint: np.ndarray,
        hist_action: np.ndarray,
        candidate_indices: np.ndarray,
    ) -> Tuple[Optional[int], Optional[float]]:
        if self.high_confidence_mse is None or self.high_confidence_mse <= 0:
            return None, None
        raw_query = self._make_raw_feature(hist_joint, hist_action).reshape(1, -1)
        raw_scores = ((self.raw_features[candidate_indices] - raw_query) ** 2).mean(axis=1)
        best_local = int(np.argmin(raw_scores))
        best_score = float(raw_scores[best_local])
        if best_score <= self.high_confidence_mse:
            return best_local, best_score
        return None, None

    def _candidate_indices(self, task_id: int) -> np.ndarray:
        all_indices = np.arange(len(self.candidates))
        if not self.same_task_only:
            return all_indices
        mask = np.array([c.task_id == task_id for c in self.candidates])
        indices = all_indices[mask]
        return indices if len(indices) else all_indices

    def _rank_candidates(
        self,
        query_traj_dir: str,
        candidate_indices: np.ndarray,
        numeric_scores: np.ndarray,
    ) -> np.ndarray:
        numeric_order = np.argsort(numeric_scores)
        if self.visual_weight <= 0:
            return numeric_order

        pool_local = numeric_order[:min(self.visual_pool, len(numeric_order))]
        query_video = os.path.join(query_traj_dir, "video.mp4")
        query_frames = read_video_frames(query_video, start=HISTORY_FRAMES - 1, count=1)
        if not query_frames:
            return numeric_order

        query_thumb = frame_thumbnail(query_frames[0])
        visual_scores = []
        for local_idx in pool_local:
            cand = self.candidates[int(candidate_indices[local_idx])]
            frames = read_video_frames(
                cand.video_path,
                start=cand.start + HISTORY_FRAMES - 1,
                count=1,
                resize_to=(96, 54),
            )
            if frames:
                visual_scores.append(float(((frame_thumbnail(frames[0]) - query_thumb) ** 2).mean()))
            else:
                visual_scores.append(1.0)

        visual_scores = np.asarray(visual_scores, dtype=np.float32)
        pool_numeric = numeric_scores[pool_local].astype(np.float32)
        norm_numeric = self._minmax(pool_numeric)
        norm_visual = self._minmax(visual_scores)
        combined = (1.0 - self.visual_weight) * norm_numeric + self.visual_weight * norm_visual

        reranked_pool = pool_local[np.argsort(combined)]
        if len(pool_local) == len(numeric_order):
            return reranked_pool
        return np.concatenate([reranked_pool, numeric_order[len(pool_local):]])

    def _align_candidate(
        self,
        candidate: RetrievalCandidate,
        hist_action: np.ndarray,
        hist_joint: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        action = candidate.future_action.astype(np.float32).copy()
        joint = candidate.future_joint.astype(np.float32).copy()

        action_delta = candidate.future_action[:, :CONTINUOUS_DIMS] - candidate.hist_last_action[:CONTINUOUS_DIMS]
        joint_delta = candidate.future_joint[:, :CONTINUOUS_DIMS] - candidate.hist_last_joint[:CONTINUOUS_DIMS]
        action[:, :CONTINUOUS_DIMS] = hist_action[-1, :CONTINUOUS_DIMS] + action_delta
        joint[:, :CONTINUOUS_DIMS] = hist_joint[-1, :CONTINUOUS_DIMS] + joint_delta
        return action, joint

    def _predict_video(self, query_traj_dir: str, candidate: RetrievalCandidate) -> List[np.ndarray]:
        query_video = os.path.join(query_traj_dir, "video.mp4")
        query_frames = read_video_frames(query_video, start=0, count=HISTORY_FRAMES)

        resize_to = None
        fallback = None
        if query_frames:
            h, w = query_frames[-1].shape[:2]
            resize_to = (w, h)
            fallback = query_frames[-1]

        candidate_frames = read_video_frames(
            candidate.video_path,
            start=candidate.start + HISTORY_FRAMES,
            count=PREDICT_FRAMES,
            resize_to=resize_to,
        )

        if not candidate_frames:
            if fallback is None:
                raise RuntimeError(f"No usable video frames for {query_traj_dir}")
            candidate_frames = [fallback.copy() for _ in range(PREDICT_FRAMES)]
        else:
            candidate_frames = pad_or_trim_frames(candidate_frames, PREDICT_FRAMES)

        if fallback is not None and self.color_match:
            candidate_frames = color_match_frames(candidate_frames, fallback)

        if fallback is not None and self.blend_frames > 0:
            blend_count = min(self.blend_frames, len(candidate_frames))
            for i in range(blend_count):
                alpha = (i + 1) / (blend_count + 1)
                blended = (1.0 - alpha) * fallback.astype(np.float32)
                blended += alpha * candidate_frames[i].astype(np.float32)
                candidate_frames[i] = np.clip(blended, 0, 255).astype(np.uint8)

        return candidate_frames

    def _minmax(self, values: np.ndarray) -> np.ndarray:
        low = float(values.min())
        high = float(values.max())
        if high - low < 1e-8:
            return np.zeros_like(values, dtype=np.float32)
        return ((values - low) / (high - low)).astype(np.float32)

    def _weights(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float32)
        if len(scores) == 1:
            return np.array([1.0], dtype=np.float32)
        scale = max(float(scores.std()), 1e-6)
        weights = np.exp(-(scores - scores.min()) / scale)
        return (weights / weights.sum()).astype(np.float32)

    def _clip(
        self,
        values: np.ndarray,
        lower: Optional[np.ndarray],
        upper: Optional[np.ndarray],
    ) -> np.ndarray:
        if lower is None or upper is None:
            return values.astype(np.float32)
        return np.clip(values, lower, upper).astype(np.float32)


def generate_retrieval_submission(
    output_dir: str,
    limit: Optional[int] = None,
    stride: int = 1,
    top_k: int = 3,
    same_task_only: bool = True,
    blend_frames: int = 3,
    feature_mode: str = "last8_aug",
    visual_weight: float = 0.12,
    visual_pool: int = 64,
    color_match: bool = True,
) -> List[Dict[str, object]]:
    from inference import create_submission

    model = RetrievalWorldModel(
        stride=stride,
        top_k=top_k,
        same_task_only=same_task_only,
        blend_frames=blend_frames,
        feature_mode=feature_mode,
        visual_weight=visual_weight,
        visual_pool=visual_pool,
        color_match=color_match,
    ).build()

    test_dirs = get_trajectory_dirs(split="test")
    if limit is not None:
        test_dirs = test_dirs[:limit]

    results: List[Dict[str, object]] = []
    for traj_dir in tqdm(test_dirs, desc="Generating retrieval submission"):
        prediction = model.predict(traj_dir)
        out_dir = create_submission(
            traj_dir,
            prediction["actions"],
            output_dir,
            pred_joints=prediction["joints"],
            video_frames=prediction["frames"],
        )
        results.append({
            "traj_name": os.path.basename(traj_dir),
            "output_dir": out_dir,
            "match_dir": prediction["match_dir"],
            "match_start": prediction["match_start"],
            "match_score": prediction["match_score"],
        })

    return results


if __name__ == "__main__":
    import argparse
    from config import OUTPUT_DIR

    parser = argparse.ArgumentParser(description="Generate a retrieval baseline submission")
    parser.add_argument("--output", default=os.path.join(OUTPUT_DIR, "submission"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--all_tasks", action="store_true")
    parser.add_argument("--blend_frames", type=int, default=3)
    parser.add_argument("--feature_mode", default="last8_aug", choices=["flat", "aug", "last8_aug"])
    parser.add_argument("--visual_weight", type=float, default=0.12)
    parser.add_argument("--visual_pool", type=int, default=64)
    parser.add_argument("--no_color_match", action="store_true")
    args = parser.parse_args()

    generate_retrieval_submission(
        output_dir=args.output,
        limit=args.limit,
        stride=args.stride,
        top_k=args.top_k,
        same_task_only=not args.all_tasks,
        blend_frames=args.blend_frames,
        feature_mode=args.feature_mode,
        visual_weight=args.visual_weight,
        visual_pool=args.visual_pool,
        color_match=not args.no_color_match,
    )
