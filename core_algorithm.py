import numpy as np
import scipy.io.wavfile as wav
import os
import tempfile
from audio_utils import (
    load_audio, 
    preprocess_audio_for_chord_detection,
    is_supported_format,
    get_supported_formats,
    AudioFormatError
)

def extract_chroma_vectorized(frequency_spectrum: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """
    向量化 Chroma 特征提取：核心性能优化点
    """
    chroma_vector = np.zeros(12)
    
    # 过滤极低频和 0Hz，防止 log2 报错（吉他 E2 弦约 82Hz）
    valid_mask = freqs > 20.0 
    valid_freqs = freqs[valid_mask]
    valid_spectrum = frequency_spectrum[valid_mask]
    
    # 物理公式：将频率(Hz) 转换为 MIDI 编号
    # 440Hz 是标准音 A4
    midi_notes = 12 * np.log2(valid_freqs / 440.0) + 69
    
    # 映射到 12 个半音阶（C, C#, D, ... B）
    note_indices = np.round(midi_notes).astype(int) % 12
    
    # 关键：使用 bincount 极速累加，替代 for 循环
    chroma_vector = np.bincount(note_indices, weights=valid_spectrum, minlength=12)
    
    # 归一化，让特征在 0-1 之间，方便后续模板匹配
    max_val = np.max(chroma_vector)
    if max_val > 0:
        chroma_vector = chroma_vector / max_val
        
    return chroma_vector


def process_audio_data(audio_data: np.ndarray, sample_rate: int) -> dict:
    """
    处理音频数据并识别和弦
    
    Args:
        audio_data: 音频数据数组
        sample_rate: 采样率
        
    Returns:
        和弦识别结果字典
    """
    # 预处理音频
    data = preprocess_audio_for_chord_detection(audio_data, sample_rate)
    
    # 核心：执行 Real FFT (针对实数信号优化，速度提升一倍)
    N = len(data)
    window = np.hamming(N)
    y_f = np.fft.rfft(data * window) 
    freqs = np.fft.rfftfreq(N, 1 / sample_rate)
    y_f_abs = np.abs(y_f)

    # 提取特征向量
    feature = extract_chroma_vectorized(y_f_abs, freqs)

    # 匹配模板（这里可以根据需要扩展）
    templates = {
        'C Major': np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]), 
        'Am':      np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]), 
        'G Major': np.array([0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1]),
        'F Major': np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]),
        'D Major': np.array([0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
        'Em':      np.array([0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0]),
        'A Major': np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]),
        'E Major': np.array([0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]),
    }

    best_chord = "Unknown"
    min_dist = float('inf')

    for name, temp in templates.items():
        dist = np.linalg.norm(feature - temp)
        if dist < min_dist:
            min_dist = dist
            best_chord = name

    return {
        "chord": best_chord,
        "confidence": round(1 - min_dist/2, 2) if min_dist < 2 else 0.0,
        "status": "success",
        "feature_vector": feature.tolist()  # 可选：返回特征向量用于调试
    }


def identify_chord(filename: str) -> dict:
    """
    供后端服务调用的核心入口函数
    支持多种音频/视频格式
    """
    if not os.path.exists(filename):
        return {"status": "error", "message": "文件不存在"}

    try:
        # 检查文件格式是否支持
        if not is_supported_format(filename):
            supported = get_supported_formats()
            return {
                "status": "error", 
                "message": f"不支持的音频格式。支持格式: {supported['audio_formats'] + supported['video_formats']}"
            }
        
        # 方法1：尝试使用librosa直接加载（支持多种格式）
        try:
            audio_data, sample_rate = load_audio(filename)
            result = process_audio_data(audio_data, sample_rate)
            result["format"] = "direct_load"
            return result
            
        except AudioFormatError as e:
            # 方法2：如果是视频文件，先提取音频
            from audio_utils import extract_audio_from_video, get_audio_format
            
            file_format = get_audio_format(filename)
            video_formats = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
            
            if file_format in video_formats:
                try:
                    # 提取音频到临时文件
                    temp_audio = extract_audio_from_video(filename)
                    
                    # 加载提取的音频
                    audio_data, sample_rate = load_audio(temp_audio)
                    result = process_audio_data(audio_data, sample_rate)
                    result["format"] = "video_extraction"
                    
                    # 清理临时文件
                    if os.path.exists(temp_audio):
                        os.remove(temp_audio)
                    
                    return result
                    
                except Exception as e2:
                    return {"status": "error", "message": f"视频音频提取失败: {str(e2)}"}
            else:
                # 方法3：尝试传统的WAV读取（向后兼容）
                try:
                    fs, data = wav.read(filename)
                    
                    # 预处理：转单声道
                    if len(data.shape) > 1:
                        data = np.mean(data, axis=1)
                    
                    result = process_audio_data(data, fs)
                    result["format"] = "legacy_wav"
                    return result
                    
                except Exception as e3:
                    return {"status": "error", "message": f"所有音频加载方法都失败: {str(e)} -> {str(e3)}"}
                    
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_supported_formats_info() -> dict:
    """
    获取支持的文件格式信息
    
    Returns:
        支持格式信息字典
    """
    return get_supported_formats()
