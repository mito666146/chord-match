"""
测试音频格式支持
"""
import os
import sys
import numpy as np
from core_algorithm import identify_chord, get_supported_formats_info
from audio_utils import is_supported_format, load_audio, get_supported_formats

def test_supported_formats():
    """测试支持格式信息"""
    print("=== 测试支持格式信息 ===")
    try:
        formats_info = get_supported_formats_info()
        print(f"支持格式信息: {formats_info}")
        
        audio_formats = formats_info.get('audio_formats', [])
        video_formats = formats_info.get('video_formats', [])
        
        print(f"\n支持的音频格式 ({len(audio_formats)}种):")
        for fmt in audio_formats:
            print(f"  - {fmt}")
        
        print(f"\n支持的视频格式 ({len(video_formats)}种):")
        for fmt in video_formats:
            print(f"  - {fmt}")
        
        return True
    except Exception as e:
        print(f"测试失败: {e}")
        return False

def test_format_detection():
    """测试格式检测"""
    print("\n=== 测试格式检测 ===")
    
    test_files = [
        "test.wav",
        "test.mp3", 
        "test.mp4",
        "test.flac",
        "test.ogg",
        "test.m4a",
        "test.avi"
    ]
    
    for filename in test_files:
        is_supported = is_supported_format(filename)
        print(f"{filename:20} -> {'支持' if is_supported else '不支持'}")
    
    return True

def test_audio_loading():
    """测试音频加载功能"""
    print("\n=== 测试音频加载功能 ===")
    
    # 创建一个测试WAV文件（使用numpy生成简单的正弦波）
    test_wav = "test_sine.wav"
    try:
        import scipy.io.wavfile as wav
        
        # 生成1秒的440Hz正弦波（A4音）
        sample_rate = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        frequency = 440.0  # A4
        audio_data = 0.5 * np.sin(2 * np.pi * frequency * t)
        
        # 保存为WAV文件
        wav.write(test_wav, sample_rate, audio_data.astype(np.float32))
        
        print(f"创建测试WAV文件: {test_wav}")
        
        # 测试加载
        if os.path.exists(test_wav):
            loaded_data, sr = load_audio(test_wav)
            print(f"加载成功: 采样率={sr}Hz, 数据长度={len(loaded_data)}")
            
            # 测试和弦识别
            print("\n=== 测试和弦识别 ===")
            result = identify_chord(test_wav)
            print(f"和弦识别结果: {result}")
            
            # 清理
            os.remove(test_wav)
            print(f"清理测试文件: {test_wav}")
            
            return True
        else:
            print("测试文件创建失败")
            return False
            
    except Exception as e:
        print(f"音频加载测试失败: {e}")
        if os.path.exists(test_wav):
            os.remove(test_wav)
        return False

def test_core_algorithm():
    """测试核心算法"""
    print("\n=== 测试核心算法 ===")
    
    # 创建一个简单的测试音频（C大调和弦：C-E-G）
    test_audio = "test_chord.wav"
    try:
        import scipy.io.wavfile as wav
        
        sample_rate = 44100
        duration = 2.0
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        
        # C大调和弦：C4(261.63Hz), E4(329.63Hz), G4(392.00Hz)
        c_freq = 261.63
        e_freq = 329.63
        g_freq = 392.00
        
        # 生成和弦音频
        chord_audio = (
            0.3 * np.sin(2 * np.pi * c_freq * t) +
            0.3 * np.sin(2 * np.pi * e_freq * t) +
            0.3 * np.sin(2 * np.pi * g_freq * t)
        )
        
        # 保存
        wav.write(test_audio, sample_rate, chord_audio.astype(np.float32))
        
        # 识别和弦
        result = identify_chord(test_audio)
        print(f"和弦识别结果: {result}")
        
        expected_chord = "C Major"
        detected_chord = result.get("chord", "")
        
        if expected_chord in detected_chord:
            print(f"✓ 正确识别 {expected_chord}，置信度: {result.get('confidence', 0):.2f}")
        else:
            print(f"✗ 期望 {expected_chord}，但识别为 {detected_chord}")
        
        # 清理
        os.remove(test_audio)
        
        return expected_chord in detected_chord
        
    except Exception as e:
        print(f"核心算法测试失败: {e}")
        if os.path.exists(test_audio):
            os.remove(test_audio)
        return False

def main():
    """主测试函数"""
    print("开始测试音频格式扩展功能...")
    
    tests = [
        ("支持格式信息", test_supported_formats),
        ("格式检测", test_format_detection),
        ("音频加载", test_audio_loading),
        ("核心算法", test_core_algorithm),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            print(f"\n{'='*50}")
            print(f"测试: {test_name}")
            print('='*50)
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"测试异常: {e}")
            results.append((test_name, False))
    
    # 汇总结果
    print(f"\n{'='*50}")
    print("测试汇总:")
    print('='*50)
    
    all_passed = True
    for test_name, success in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{test_name:20} {status}")
        if not success:
            all_passed = False
    
    print(f"\n总体结果: {'所有测试通过！' if all_passed else '部分测试失败'}")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
