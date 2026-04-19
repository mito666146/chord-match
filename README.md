# 吉他和弦识别服务 - 多格式支持

这是一个高可用的吉他和弦识别服务，现在支持多种音频和视频格式。

## 新增功能

原本只能处理WAV格式，现在扩展支持以下格式：

### 支持的音频格式
- WAV/WAVE
- MP3
- FLAC
- OGG/OGA
- AAC
- WMA
- AIFF/AIF/AIFC

### 支持的视频格式（自动提取音频）
- MP4, M4A, M4B
- AVI
- MOV
- MKV
- FLV
- WMV

## 安装依赖

```bash
pip install -r requirements.txt
```

如果没有requirements.txt，可以手动安装：

```bash
pip install fastapi uvicorn numpy scipy librosa pydub soundfile ffmpeg-python
```

## 运行服务

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

服务将在 http://localhost:8000 启动。

## API端点

### 1. 根目录 (GET /)
显示服务信息和可用端点。

```bash
curl http://localhost:8000/
```

### 2. 获取支持格式 (GET /formats)
查看支持的所有音频/视频格式。

```bash
curl http://localhost:8000/formats
```

### 3. 和弦识别 (POST /analyze)
上传音频/视频文件进行和弦识别。

```bash
curl -X POST -F "file=@your_audio.mp3" http://localhost:8000/analyze
```

## 示例响应

成功识别：
```json
{
  "chord": "C Major",
  "confidence": 0.95,
  "status": "success",
  "feature_vector": [...],
  "format": "direct_load",
  "filename": "your_audio.mp3",
  "file_size": 1024000,
  "file_format": "mp3"
}
```

错误响应：
```json
{
  "status": "error",
  "message": "不支持的音频格式"
}
```

## 技术架构

### 1. 音频处理模块 (`audio_utils.py`)
- 格式检测和验证
- 音频格式转换（使用pydub）
- 音频加载（使用librosa和soundfile）
- 视频音频提取
- 音频预处理（归一化、滤波、截取）

### 2. 核心算法 (`core_algorithm.py`)
- 向量化Chroma特征提取
- 多格式音频加载支持
- 和弦模板匹配
- 向后兼容WAV格式

### 3. Web服务 (`main.py`)
- FastAPI RESTful接口
- 文件上传处理
- 进程池并行处理
- 格式验证和错误处理

## 性能优化

1. **进程池**: 使用`ProcessPoolExecutor`处理CPU密集型的和弦识别任务
2. **向量化计算**: 使用NumPy向量化操作替代Python循环
3. **内存管理**: 自动清理临时文件，避免内存泄漏
4. **格式缓存**: 直接加载支持格式，减少转换开销

## 测试

运行测试脚本验证功能：

```bash
python test_audio_formats.py
```

## 故障排除

### 1. "Couldn't find ffmpeg or avconv" 警告
某些格式转换需要ffmpeg。安装ffmpeg：
- Windows: 从 https://ffmpeg.org/download.html 下载并添加到PATH
- 或使用: `pip install ffmpeg-python`

### 2. 音频加载失败
确保已安装所有依赖：
```bash
pip install librosa pydub soundfile
```

### 3. 内存不足
对于大文件，服务会自动截取中间10秒进行分析。

## 扩展性

### 添加新和弦模板
在`core_algorithm.py`的`process_audio_data`函数中，向`templates`字典添加新的和弦模板。

### 支持新格式
在`audio_utils.py`的`is_supported_format`函数中添加新的文件扩展名。

## 许可证

MIT License
