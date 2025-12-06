"""LR-ASD Active Speaker Detection model wrapper for TensorRT/ONNX Runtime inference."""

from __future__ import annotations
import os
import cv2
import numpy as np
import python_speech_features
from typing import List, Optional, Tuple

from scipy.io import wavfile


class LRASDWrapper:
    """Wrapper for LR-ASD active speaker detection model using ONNX Runtime."""
    
    def __init__(self, model_path: str, providers: Optional[List] = None):
        """
        Initialize the LR-ASD wrapper.
        
        Args:
            model_path: Path to the ONNX model file
            providers: ONNX Runtime execution providers (e.g., ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
        """
        self.model_path = model_path
        self.providers = providers or ['CPUExecutionProvider']
        self._available = False
        
        self._onnx_dtypes_to_np = {
            "tensor(float)": np.float32,
            "tensor(uint8)": np.uint8,
            "tensor(int8)": np.int8,
        }
        
        self._face_size = 112
        
        self._load_model()
    
    def _load_model(self):
        """Load the ONNX model."""
        if not os.path.exists(self.model_path):
            print(f"LR-ASD model not found: {self.model_path}")
            return
        
        import onnxruntime
        onnxruntime.set_default_logger_severity(3)
        
        session_option = onnxruntime.SessionOptions()
        session_option.log_severity_level = 3
        
        self._interpreter = onnxruntime.InferenceSession(
            self.model_path,
            sess_options=session_option,
            providers=self.providers,
        )
        
        self._input_names = [inp.name for inp in self._interpreter.get_inputs()]
        self._input_dtypes = [
            self._onnx_dtypes_to_np.get(inp.type, np.float32) 
            for inp in self._interpreter.get_inputs()
        ]
        self._output_names = [out.name for out in self._interpreter.get_outputs()]
        
        self._available = True
        print(f"LR-ASD model loaded: {self.model_path}")
        print(f"  Inputs: {self._input_names}")
        print(f"  Outputs: {self._output_names}")
        print(f"  Providers: {self._interpreter.get_providers()}")
    
    def is_ready(self) -> bool:
        """Check if the model is ready for inference."""
        return self._available
    
    def preprocess_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        num_frames: Optional[int] = None,
        fps: float = 25.0,
    ) -> np.ndarray:
        """
        Preprocess audio to MFCC features.
        
        Args:
            audio: Raw audio waveform (1D numpy array)
            sample_rate: Audio sample rate (default: 16000)
            num_frames: Number of video frames to align with (optional)
            fps: Video frame rate (default: 25.0)
        
        Returns:
            MFCC features with shape (1, T*4, 13)
        """
        mfcc = python_speech_features.mfcc(
            audio, 
            sample_rate, 
            numcep=13, 
            winlen=0.025 * 25 / fps, 
            winstep=0.010 * 25 / fps
        )
        
        if num_frames is not None:
            max_audio = int(num_frames * 4)
            if mfcc.shape[0] < max_audio:
                shortage = max_audio - mfcc.shape[0]
                mfcc = np.pad(mfcc, ((0, shortage), (0, 0)), 'wrap')
            mfcc = mfcc[:max_audio, :]
        
        mfcc = mfcc.astype(np.float32)
        mfcc = np.expand_dims(mfcc, axis=0)
        
        return mfcc
    
    def preprocess_visual(
        self,
        frames: List[np.ndarray],
        face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> np.ndarray:
        """
        Preprocess visual frames (face crops).
        
        Args:
            frames: List of face crop images (BGR or grayscale)
            face_boxes: Optional list of (x1, y1, x2, y2) boxes to crop from frames
        
        Returns:
            Visual features with shape (1, T, 112, 112)
        """
        processed_faces = []
        
        for i, frame in enumerate(frames):
            if face_boxes is not None and i < len(face_boxes):
                x1, y1, x2, y2 = face_boxes[i]
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                
                if x2 > x1 and y2 > y1:
                    face = frame[y1:y2, x1:x2]
                else:
                    face = frame
            else:
                face = frame
            
            if len(face.shape) == 3:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            
            face = cv2.resize(face, (self._face_size, self._face_size))
            processed_faces.append(face)
        
        faces = np.array(processed_faces, dtype=np.float32)
        faces = np.expand_dims(faces, axis=0)
        
        return faces
    
    def __call__(
        self,
        audio_feature: np.ndarray,
        visual_feature: np.ndarray,
    ) -> np.ndarray:
        """
        Run inference on audio and visual features.
        
        Args:
            audio_feature: MFCC features with shape (1, T*4, 13)
            visual_feature: Visual features with shape (1, T, 112, 112)
        
        Returns:
            Per-frame speaking scores with shape (T,)
        """
        if not self.is_ready():
            return np.array([])
        
        audio_feature = audio_feature.astype(self._input_dtypes[0])
        visual_feature = visual_feature.astype(self._input_dtypes[1])
        
        outputs = self._interpreter.run(
            self._output_names,
            {
                self._input_names[0]: audio_feature,
                self._input_names[1]: visual_feature,
            }
        )
        
        scores = outputs[0]
        return scores
    
    def infer_from_clip(
        self,
        video_path: str,
        audio_path: Optional[str] = None,
        duration: float = 1.0,
    ) -> np.ndarray:
        """
        Run inference on a video clip.
        
        Args:
            video_path: Path to video file (with face crops)
            audio_path: Path to audio file (optional, extracted from video if not provided)
            duration: Duration in seconds to process
        
        Returns:
            Per-frame speaking scores
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video: {video_path}")
            return np.array([])
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        num_frames = int(duration * fps)
        
        frames = []
        while len(frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            face = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face = cv2.resize(face, (self._face_size, self._face_size))
            frames.append(face)
        cap.release()
        
        if not frames:
            return np.array([])
        
        if audio_path is None:
            audio_path = video_path.replace('.avi', '.wav').replace('.mp4', '.wav')
        
        if not os.path.exists(audio_path):
            print(f"Error: Audio file not found: {audio_path}")
            return np.array([])
        
        sample_rate, audio = wavfile.read(audio_path)
        
        visual_feature = np.array(frames, dtype=np.float32)
        visual_feature = np.expand_dims(visual_feature, axis=0)
        
        audio_feature = self.preprocess_audio(audio, sample_rate, len(frames), fps)
        
        return self(audio_feature, visual_feature)


def get_providers(execution_provider: str = 'cpu') -> List[str]:
    """
    Get ONNX Runtime execution providers based on the specified provider type.
    
    Args:
        execution_provider: One of 'cpu', 'cuda', 'tensorrt'
    
    Returns:
        List of execution provider names
    """
    if execution_provider == 'tensorrt':
        return [
            'TensorrtExecutionProvider',
            'CUDAExecutionProvider',
            'CPUExecutionProvider',
        ]
    elif execution_provider == 'cuda':
        return [
            'CUDAExecutionProvider',
            'CPUExecutionProvider',
        ]
    else:
        return ['CPUExecutionProvider']
