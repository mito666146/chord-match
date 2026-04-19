from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
import uuid
import asyncio
from concurrent.futures import ProcessPoolExecutor # 进程池，用于执行 CPU 密集型任务
from core_algorithm import identify_chord, get_supported_formats_info
from audio_utils import is_supported_format

app = FastAPI(title="高可用吉他和弦识别服务 - 多格式支持")
TEMP_DIR = "temp_audio"
os.makedirs(TEMP_DIR, exist_ok=True)

#进程池，专门用来执行 CPU 密集型的和弦识别任务
process_pool = ProcessPoolExecutor(max_workers=4) 

@app.get("/")
def read_root():
    return {
        "message": "和弦解析服务已就绪，支持多种音频/视频格式",
        "endpoints": {
            "GET /": "此信息页面",
            "GET /formats": "查看支持的文件格式",
            "POST /analyze": "上传音频/视频文件进行和弦识别"
        },
        "note": "支持格式包括: wav, mp3, mp4, flac, ogg, aac, m4a, avi, mov 等"
    }

@app.get("/formats")
def get_supported_formats():
    """
    获取支持的文件格式信息
    """
    try:
        formats_info = get_supported_formats_info()
        return {
            "status": "success",
            "supported_formats": formats_info
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"获取格式信息失败: {str(e)}"
        }

@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """
    上传音频/视频文件进行和弦识别
    
    支持格式:
    - 音频: wav, mp3, flac, ogg, aac, wma, aiff
    - 视频: mp4, m4a, m4b, avi, mov, mkv, flv, wmv
    """
    # 验证文件扩展名
    file_extension = os.path.splitext(file.filename)[1].lower().lstrip('.')
    if not file_extension:
        raise HTTPException(status_code=400, detail="文件没有扩展名")
    
    file_id = str(uuid.uuid4())
    temp_file_path = os.path.join(TEMP_DIR, f"{file_id}_{file.filename}")

    try:
        # 将上传的文件保存到临时目录
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 检查文件格式是否支持
        if not is_supported_format(temp_file_path):
            formats_info = get_supported_formats_info()
            supported_formats = formats_info.get('audio_formats', []) + formats_info.get('video_formats', [])
            raise HTTPException(
                status_code=400, 
                detail=f"不支持的文件格式 '{file_extension}'。支持格式: {', '.join(supported_formats)}"
            )
        
        # 在进程池中执行和弦识别（CPU密集型任务）
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(process_pool, identify_chord, temp_file_path)
        
        # 如果识别失败，返回错误
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message", "和弦识别失败"))
        
        # 添加文件信息到结果
        result["filename"] = file.filename
        result["file_size"] = os.path.getsize(temp_file_path)
        result["file_format"] = file_extension
        
        return result
        
    except HTTPException:
        # 重新抛出HTTP异常
        raise
    except Exception as e:
        # 其他异常
        raise HTTPException(status_code=500, detail=f"服务器内部错误: {str(e)}")
    
    finally:
        # 无论成功还是失败，都要确保临时文件被删除，避免磁盘空间泄漏
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except:
                pass  # 忽略删除错误
