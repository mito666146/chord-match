"""
音频工具模块：处理多种音频/视频格式的转换和预处理
支持格式：wav, mp3, mp4, m4a, flac, ogg, aac 等
"""
import os
import tempfile
from typing import Tuple, Optional
import numpy as np

try:
    import librosa
    import soundfile as sf
    from pydub import AudioSegment
    HAS_AUDIO_LIBS = True
except ImportError as e:
    print(f"音频库导入错误: {e}")
    HAS_AUDIO_LIBS = False


class AudioFormatError(Exception):
    """音频格式错误异常"""
    pass


def get_audio_format(filename: str) -> str:
    """
    获取音频文件格式
    
    Args:
        filename: 音频文件路径
        
    Returns:
        文件扩展名（小写，不带点）
    """
    _, ext = os.path.splitext(filename)
    return ext.lower().lstrip('.')


def is_supported_format(filename: str) -> bool:
    """
    检查文件格式是否支持
    
    Args:
        filename: 音频文件路径
        
    Returns:
        是否支持该格式
    """
    if not HAS_AUDIO_LIBS:
        return False
        
    supported_formats = {
        'wav', 'wave',
        'mp3',
        'mp4', 'm4a', 'm4b',
        'flac',
        'ogg', 'oga',
        'aac',
        'wma',
        'aiff', 'aif', 'aifc'
    }
    
    file_format = get_audio_format(filename)
    return file_format in supported_formats


def convert_to_wav(input_file: str, output_file: Optional[str] = None) -> str:
    """
    将任意支持的音频格式转换为WAV格式
    
    Args:
        input_file: 输入音频文件路径
        output_file: 输出WAV文件路径（可选，如为None则创建临时文件）
        
    Returns:
        转换后的WAV文件路径
        
    Raises:
        AudioFormatError: 如果格式不支持或转换失败
    """
    if not HAS_AUDIO_LIBS:
        raise AudioFormatError("音频处理库未安装")
    
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"文件不存在: {input_file}")
    
    if not is_supported_format(input_file):
        raise AudioFormatError(f"不支持的音频格式: {get_audio_format(input_file)}")
    
    try:
        # 如果已经是WAV格式，直接返回
        if get_audio_format(input_file) in ['wav', 'wave']:
            return input_file
        
        # 创建输出文件路径
        if output_file is None:
            # 创建临时WAV文件
            temp_dir = tempfile.gettempdir()
            temp_name = os.path.basename(input_file).rsplit('.', 1)[0] + '_converted.wav'
            output_file = os.path.join(temp_dir, temp_name)
        
        # 使用pydub进行格式转换
        audio = AudioSegment.from_file(input_file)
        
        # 转换为单声道，16位，44100Hz（标准CD质量）
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(44100)
        audio = audio.set_sample_width(2)  # 16位
        
        # 导出为WAV
        audio.export(output_file, format='wav')
        
        return output_file
        
    except Exception as e:
        raise AudioFormatError(f"音频转换失败: {str(e)}")


def load_audio(file_path: str, target_sr: int = 44100) -> Tuple[np.ndarray, int]:
    """
    加载音频文件，返回音频数据和采样率
    
    Args:
        file_path: 音频文件路径
        target_sr: 目标采样率（默认44100Hz）
        
    Returns:
        (audio_data, sample_rate)
        
    Raises:
        AudioFormatError: 如果加载失败
    """
    if not HAS_AUDIO_LIBS:
        raise AudioFormatError("音频处理库未安装")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    try:
        # 使用librosa加载音频（支持多种格式）
        audio_data, sample_rate = librosa.load(
            file_path, 
            sr=target_sr,  # 重采样到目标采样率
            mono=True,     # 转换为单声道
            duration=None  # 加载整个文件
        )
        
        return audio_data, sample_rate
        
    except Exception as e:
        # 如果librosa失败，尝试先转换为WAV再加载
        try:
            # 转换为临时WAV文件
            temp_wav = convert_to_wav(file_path)
            
            # 使用soundfile加载WAV
            audio_data, sample_rate = sf.read(temp_wav)
            
            # 转换为单声道（如果立体声）
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            # 重采样到目标采样率
            if sample_rate != target_sr:
                import scipy.signal as sp
                num_samples = int(len(audio_data) * target_sr / sample_rate)
                audio_data = sp.resample(audio_data, num_samples)
                sample_rate = target_sr
            
            # 清理临时文件
            if temp_wav != file_path and os.path.exists(temp_wav):
                os.remove(temp_wav)
            
            return audio_data, sample_rate
            
        except Exception as e2:
            raise AudioFormatError(f"音频加载失败: {str(e)} -> {str(e2)}")


def extract_audio_from_video(video_file: str, output_audio: Optional[str] = None) -> str:
    """
    从视频文件中提取音频
    
    Args:
        video_file: 视频文件路径（如mp4）
        output_audio: 输出音频文件路径（可选）
        
    Returns:
        提取的音频文件路径
        
    Raises:
        AudioFormatError: 如果提取失败
    """
    if not HAS_AUDIO_LIBS:
        raise AudioFormatError("音频处理库未安装")
    
    video_formats = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
    file_format = get_audio_format(video_file)
    
    if file_format not in video_formats:
        raise AudioFormatError(f"不是视频文件格式: {file_format}")
    
    try:
        # 使用pydub从视频中提取音频
        video = AudioSegment.from_file(video_file)
        
        # 创建输出文件路径
        if output_audio is None:
            temp_dir = tempfile.gettempdir()
            temp_name = os.path.basename(video_file).rsplit('.', 1)[0] + '_audio.wav'
            output_audio = os.path.join(temp_dir, temp_name)
        
        # 导出为WAV
        video.export(output_audio, format='wav')
        
        return output_audio
        
    except Exception as e:
        raise AudioFormatError(f"视频音频提取失败: {str(e)}")


def preprocess_audio_for_chord_detection(audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    为和弦检测预处理音频数据
    
    Args:
        audio_data: 原始音频数据
        sample_rate: 采样率
        
    Returns:
        预处理后的音频数据
    """
    # 1. 归一化
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        audio_data = audio_data / max_val
    
    # 2. 高通滤波（去除低频噪声）
    from scipy import signal
    nyquist = sample_rate / 2
    cutoff = 80  # 80Hz，去除低于吉他最低弦的频率
    b, a = signal.butter(4, cutoff / nyquist, btype='high')
    audio_data = signal.filtfilt(b, a, audio_data)
    
    # 3. 如果音频太长，截取中间部分（10秒）
    max_duration = 10  # 秒
    max_samples = max_duration * sample_rate
    
    if len(audio_data) > max_samples:
        # 取中间部分
        start = (len(audio_data) - max_samples) // 2
        audio_data = audio_data[start:start + max_samples]
    
    return audio_data


def get_supported_formats() -> dict:
    """
    获取支持的文件格式信息
    
    Returns:
        格式信息字典
    """
    if not HAS_AUDIO_LIBS:
        return {"error": "音频处理库未安装"}
    
    return {
        "audio_formats": [
            "wav", "wave",
            "mp3",
            "flac",
            "ogg", "oga",
            "aac",
            "wma",
            "aiff", "aif", "aifc"
        ],
        "video_formats": [
            "mp4", "m4a", "m4b",
            "avi", "mov", "mkv", "flv", "wmv"
        ],
        "libraries_available": {
            "librosa": True,
            "pydub": True,
            "soundfile": True
        }
    }
