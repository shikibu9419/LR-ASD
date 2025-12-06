#!/usr/bin/env python
"""
Demo script for LR-ASD active speaker detection using TensorRT/ONNX Runtime.

This script demonstrates how to use the LR-ASD model for active speaker detection
on video clips with pre-extracted face crops and audio.

Usage:
    # Process a single video clip (with corresponding .wav file)
    python demo_asd.py -v path/to/face_clip.avi
    
    # Process with TensorRT acceleration
    python demo_asd.py -v path/to/face_clip.avi -ep tensorrt
    
    # Process with CUDA acceleration
    python demo_asd.py -v path/to/face_clip.avi -ep cuda
    
    # Specify custom model path
    python demo_asd.py -v path/to/face_clip.avi -m path/to/lr_asd.onnx

Note: This demo expects pre-processed face clips (224x224 video with corresponding audio).
For full video processing with face detection and tracking, use Columbia_test.py.
"""

import os
import sys
import cv2
import time
import numpy as np
from argparse import ArgumentParser
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorrt.models import LRASDWrapper, get_providers
from tensorrt.utils import FaceTrack, visualize_asd


def process_video_clip(
    video_path: str,
    audio_path: str,
    model: LRASDWrapper,
    duration_set: List[float] = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0],
) -> np.ndarray:
    """
    Process a video clip and return per-frame speaking scores.
    
    This follows the same multi-duration averaging approach as Columbia_test.py
    for more reliable results.
    
    Args:
        video_path: Path to video file (face crops)
        audio_path: Path to audio file
        model: LRASDWrapper instance
        duration_set: List of durations to average over
    
    Returns:
        Per-frame speaking scores
    """
    import python_speech_features
    from scipy.io import wavfile
    
    _, audio = wavfile.read(audio_path)
    audio_feature = python_speech_features.mfcc(audio, 16000, numcep=13, winlen=0.025, winstep=0.010)
    
    cap = cv2.VideoCapture(video_path)
    video_frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        face = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(face, (224, 224))
        face = face[56:168, 56:168]
        video_frames.append(face)
    cap.release()
    
    video_feature = np.array(video_frames)
    
    length = min((audio_feature.shape[0] - audio_feature.shape[0] % 4) / 100, video_feature.shape[0] / 25)
    audio_feature = audio_feature[:int(round(length * 100)), :]
    video_feature = video_feature[:int(round(length * 25)), :, :]
    
    all_scores = []
    for duration in duration_set:
        num_frames = int(length * 25)
        batch_size = int(np.ceil(length / duration))
        scores = []
        
        for i in range(batch_size):
            start_audio = int(i * duration * 100)
            end_audio = int((i + 1) * duration * 100)
            start_video = int(i * duration * 25)
            end_video = int((i + 1) * duration * 25)
            
            input_audio = audio_feature[start_audio:end_audio, :]
            input_video = video_feature[start_video:end_video, :, :]
            
            if input_audio.shape[0] == 0 or input_video.shape[0] == 0:
                continue
            
            input_audio = np.expand_dims(input_audio, axis=0).astype(np.float32)
            input_video = np.expand_dims(input_video, axis=0).astype(np.float32)
            
            score = model(input_audio, input_video)
            scores.extend(score.tolist())
        
        all_scores.append(scores)
    
    final_scores = np.round(np.mean(np.array(all_scores), axis=0), 1).astype(float)
    return final_scores


def demo_single_clip(args):
    """Demo processing a single video clip."""
    providers = get_providers(args.execution_provider)
    model = LRASDWrapper(args.model, providers)
    
    if not model.is_ready():
        print("Error: Model not loaded")
        return
    
    video_path = args.video
    audio_path = args.audio or video_path.replace('.avi', '.wav').replace('.mp4', '.wav')
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found: {audio_path}")
        return
    
    print(f"Processing video: {video_path}")
    print(f"Audio: {audio_path}")
    
    start_time = time.perf_counter()
    scores = process_video_clip(video_path, audio_path, model)
    elapsed = time.perf_counter() - start_time
    
    print(f"\nProcessing time: {elapsed*1000:.1f}ms")
    print(f"Number of frames: {len(scores)}")
    print(f"Scores: {scores}")
    
    speaking_frames = np.sum(scores > args.speaking_threshold)
    print(f"\nSpeaking frames (score > {args.speaking_threshold}): {speaking_frames}/{len(scores)}")
    
    if speaking_frames > len(scores) / 2:
        print("Result: SPEAKING")
    else:
        print("Result: NOT SPEAKING")


def demo_visualization(args):
    """Demo with visualization output."""
    providers = get_providers(args.execution_provider)
    model = LRASDWrapper(args.model, providers)
    
    if not model.is_ready():
        print("Error: Model not loaded")
        return
    
    video_path = args.video
    audio_path = args.audio or video_path.replace('.avi', '.wav').replace('.mp4', '.wav')
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found: {audio_path}")
        return
    
    scores = process_video_clip(video_path, audio_path, model)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    output_path = args.output or video_path.replace('.avi', '_asd.avi').replace('.mp4', '_asd.mp4')
    video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter.fourcc(*'XVID'), fps, (w, h))
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx < len(scores):
            score = scores[frame_idx]
            
            track = FaceTrack(
                track_id=0,
                x1=0,
                y1=0,
                x2=w,
                y2=h,
                score=score,
            )
            
            frame = visualize_asd(frame, [track], args.speaking_threshold)
        
        video_writer.write(frame)
        frame_idx += 1
    
    cap.release()
    video_writer.release()
    
    print(f"Output saved to: {output_path}")


def main():
    parser = ArgumentParser(description="LR-ASD Active Speaker Detection Demo")
    parser.add_argument('-m', '--model', type=str, default='lr_asd.onnx',
                        help='Path to ONNX model file')
    parser.add_argument('-v', '--video', type=str, required=True,
                        help='Path to video file (face clip)')
    parser.add_argument('-a', '--audio', type=str, default=None,
                        help='Path to audio file (optional, defaults to video path with .wav extension)')
    parser.add_argument('-ep', '--execution_provider', type=str,
                        choices=['cpu', 'cuda', 'tensorrt'], default='cpu',
                        help='Execution provider')
    parser.add_argument('-st', '--speaking_threshold', type=float, default=0.0,
                        help='Threshold for determining active speaker')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='Output video path (for visualization mode)')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization output video')
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_model_path = os.path.join(os.path.dirname(script_dir), 'lr_asd.onnx')
        if os.path.exists(alt_model_path):
            args.model = alt_model_path
        else:
            print(f"Error: Model file not found: {args.model}")
            print("Please run export_onnx.py first to generate the ONNX model.")
            return
    
    if args.visualize:
        demo_visualization(args)
    else:
        demo_single_clip(args)


if __name__ == '__main__':
    main()
