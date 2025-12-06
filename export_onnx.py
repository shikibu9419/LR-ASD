#!/usr/bin/env python
"""
Export LR-ASD model to ONNX format for TensorRT inference.

Usage:
    python export_onnx.py --model weight/pretrain_AVA.model --output lr_asd.onnx
    python export_onnx.py --model weight/finetuning_TalkSet.model --output lr_asd_talkset.onnx
"""

import argparse
import torch
import torch.nn as nn
import numpy as np

from model.Encoder import Audio_Block, Visual_Block
from model.Classifier import Fusion, Detector


class audio_encoder_onnx(nn.Module):
    """ONNX-compatible audio encoder using MaxPool2d instead of MaxPool3d."""
    
    def __init__(self):
        super(audio_encoder_onnx, self).__init__()
        
        self.block1 = Audio_Block(1, 32, 5, 3)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))

        self.block2 = Audio_Block(32, 64, 5, 3)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))
        
        self.block3 = Audio_Block(64, 128, 5, 3)
            
    def forward(self, x):
        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.pool2(x)

        x = self.block3(x)

        x = torch.mean(x, dim=2, keepdim=True)
        x = x.squeeze(2).transpose(1, 2)
        
        return x


class visual_encoder_onnx(nn.Module):
    """ONNX-compatible visual encoder."""
    
    def __init__(self):
        super(visual_encoder_onnx, self).__init__()

        self.block1 = Visual_Block(1, 32, 5, 3, is_down=True)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        self.block2 = Visual_Block(32, 64, 5, 3)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        
        self.block3 = Visual_Block(64, 128, 5, 3)

        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        x = self.block1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = x.transpose(1, 2)
        B, T, C, W, H = x.shape  
        x = x.reshape(B*T, C, W, H)

        x = self.maxpool(x)

        x = x.view(B, T, C)  
        
        return x


class ASD_Model_ONNX(nn.Module):
    """ONNX-compatible ASD model."""
    
    def __init__(self):
        super(ASD_Model_ONNX, self).__init__()
        
        self.visualEncoder = visual_encoder_onnx()
        self.audioEncoder = audio_encoder_onnx()
        self.fusion = Fusion(256)
        self.detector = Detector(256)

    def forward_visual_frontend(self, x):
        B, T, W, H = x.shape  
        x = x.view(B, 1, T, W, H)
        x = (x / 255 - 0.4161) / 0.1688
        x = self.visualEncoder(x)
        return x

    def forward_audio_frontend(self, x):    
        x = x.unsqueeze(1).transpose(2, 3)     
        x = self.audioEncoder(x)
        return x

    def forward_audio_visual_backend(self, x1, x2):  
        x = self.fusion(x1, x2)
        x = self.detector(x)  
        x = torch.reshape(x, (-1, 128))
        return x    


class ASDInferenceModel(nn.Module):
    """
    Combined ASD model with classification head for inference.
    Takes audio MFCC features and visual face frames, outputs per-frame speaking scores.
    """
    
    def __init__(self):
        super(ASDInferenceModel, self).__init__()
        self.asd_model = ASD_Model_ONNX()
        self.fc = nn.Linear(128, 2)
    
    def forward(self, audio_feature: torch.Tensor, visual_feature: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for inference.
        
        Args:
            audio_feature: MFCC features, shape (B, T*4, 13) where T is number of video frames
            visual_feature: Grayscale face frames, shape (B, T, 112, 112)
        
        Returns:
            scores: Per-frame speaking scores, shape (B*T,)
        """
        audio_embed = self.asd_model.forward_audio_frontend(audio_feature)
        visual_embed = self.asd_model.forward_visual_frontend(visual_feature)
        out = self.asd_model.forward_audio_visual_backend(audio_embed, visual_embed)
        
        x = self.fc(out)
        scores = x[:, 1]
        
        return scores


def load_weights(model: ASDInferenceModel, checkpoint_path: str) -> None:
    """
    Load weights from ASD checkpoint into inference model.
    
    Args:
        model: ASDInferenceModel instance
        checkpoint_path: Path to .model checkpoint file
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model_state = model.state_dict()
    
    for name, param in checkpoint.items():
        orig_name = name
        
        if name.startswith('model.'):
            new_name = name.replace('model.', 'asd_model.')
        elif name.startswith('lossAV.FC.'):
            new_name = name.replace('lossAV.FC.', 'fc.')
        else:
            continue
        
        if new_name not in model_state:
            print(f"Skipping {orig_name} -> {new_name} (not in model)")
            continue
        
        if model_state[new_name].size() != param.size():
            print(f"Size mismatch for {new_name}: model {model_state[new_name].size()}, checkpoint {param.size()}")
            continue
        
        model_state[new_name].copy_(param)
    
    print(f"Loaded weights from {checkpoint_path}")


def export_onnx(
    model: ASDInferenceModel,
    output_path: str,
    num_frames: int = 25,
    opset_version: int = 12,
) -> None:
    """
    Export model to ONNX format.
    
    Args:
        model: ASDInferenceModel instance
        output_path: Output ONNX file path
        num_frames: Number of video frames for dummy input (T)
        opset_version: ONNX opset version
    """
    model.eval()
    
    batch_size = 1
    audio_frames = num_frames * 4
    
    dummy_audio = torch.randn(batch_size, audio_frames, 13)
    dummy_visual = torch.randn(batch_size, num_frames, 112, 112)
    
    with torch.no_grad():
        output = model(dummy_audio, dummy_visual)
        print(f"Test forward pass - output shape: {output.shape}")
    
    torch.onnx.export(
        model,
        (dummy_audio, dummy_visual),
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['audio_feature', 'visual_feature'],
        output_names=['scores'],
        dynamic_axes={
            'audio_feature': {0: 'batch_size', 1: 'audio_frames'},
            'visual_feature': {0: 'batch_size', 1: 'video_frames'},
            'scores': {0: 'num_scores'},
        },
    )
    
    print(f"Exported ONNX model to {output_path}")
    
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validation passed")


def verify_onnx(
    pytorch_model: ASDInferenceModel,
    onnx_path: str,
    num_frames: int = 25,
    rtol: float = 1e-3,
    atol: float = 1e-5,
) -> bool:
    """
    Verify ONNX model outputs match PyTorch model.
    
    Args:
        pytorch_model: PyTorch model
        onnx_path: Path to ONNX model
        num_frames: Number of video frames for test input
        rtol: Relative tolerance for comparison
        atol: Absolute tolerance for comparison
    
    Returns:
        True if outputs match within tolerance
    """
    import onnxruntime
    
    pytorch_model.eval()
    
    batch_size = 1
    audio_frames = num_frames * 4
    
    test_audio = torch.randn(batch_size, audio_frames, 13)
    test_visual = torch.randn(batch_size, num_frames, 112, 112)
    
    with torch.no_grad():
        pytorch_output = pytorch_model(test_audio, test_visual).numpy()
    
    session = onnxruntime.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    onnx_output = session.run(
        None,
        {
            'audio_feature': test_audio.numpy(),
            'visual_feature': test_visual.numpy(),
        }
    )[0]
    
    is_close = np.allclose(pytorch_output, onnx_output, rtol=rtol, atol=atol)
    
    max_diff = np.max(np.abs(pytorch_output - onnx_output))
    print(f"Max difference between PyTorch and ONNX outputs: {max_diff}")
    print(f"Outputs match: {is_close}")
    
    return is_close


def main():
    parser = argparse.ArgumentParser(description="Export LR-ASD model to ONNX")
    parser.add_argument('--model', type=str, default='weight/pretrain_AVA.model',
                        help='Path to pretrained model weights')
    parser.add_argument('--output', type=str, default='lr_asd.onnx',
                        help='Output ONNX file path')
    parser.add_argument('--num_frames', type=int, default=25,
                        help='Number of video frames for dummy input')
    parser.add_argument('--opset', type=int, default=12,
                        help='ONNX opset version')
    parser.add_argument('--verify', action='store_true',
                        help='Verify ONNX output matches PyTorch')
    args = parser.parse_args()
    
    print("Creating ASDInferenceModel...")
    model = ASDInferenceModel()
    
    print(f"Loading weights from {args.model}...")
    load_weights(model, args.model)
    
    print(f"Exporting to ONNX (opset {args.opset})...")
    export_onnx(model, args.output, args.num_frames, args.opset)
    
    if args.verify:
        print("Verifying ONNX model...")
        verify_onnx(model, args.output, args.num_frames)
    
    print("Done!")


if __name__ == '__main__':
    main()
