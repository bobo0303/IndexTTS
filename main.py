from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
import os  
import time  
import pytz  
import logging  
import logging.handlers
import uvicorn  
import datetime  
import threading 
from queue import Queue  
from threading import Thread, Event  

if not os.path.exists("./audio"):  
    os.mkdir("./audio")  
if not os.path.exists("./logs"):  
    os.mkdir("./logs")  
    
from api.model import Model
from api.threading_api import text_to_speech, stop_thread, waiting_times
from lib.base_object import BaseResponse  
from lib.constant import MODEL_NAMES, UPLINIT_TIME


    
# Configure logging  
log_format = "%(asctime)s - %(message)s"  # Output timestamp and message content  
log_file = "logs/app.log"  
logging.basicConfig(level=logging.INFO, format=log_format)  
  
# Create a file handler  
file_handler = logging.handlers.RotatingFileHandler(  
    log_file, maxBytes=10*1024*1024, backupCount=5  
)  
file_handler.setFormatter(logging.Formatter(log_format))  
  
# Create a console handler  
console_handler = logging.StreamHandler()  
console_handler.setFormatter(logging.Formatter(log_format))  
  
logger = logging.getLogger(__name__)  
logger.setLevel(logging.INFO)  # Ensure logger level is set to INFO or lower  
  
# Clear existing handlers to prevent duplicate logs  
if not logger.handlers:  
    logger.addHandler(file_handler)  
    logger.addHandler(console_handler)  # Add console handler 

logger.propagate = False  
  
# Configure UTC+8 time  
utc_now = datetime.datetime.now(pytz.utc)  
tz = pytz.timezone('Asia/Taipei')  
local_now = utc_now.astimezone(tz)  
  
app = FastAPI()  
model = Model()

##############################################################################  

@app.get("/")  
def HelloWorld(name: str = None):
    return {"Hello": f"World {name}"}  

##############################################################################  
  
@app.on_event("startup")  
async def load_default_model_preheat():  
    """  
    The process of loading the default model and preheating on startup.  
  
    This function loads the default model and preheats it by running a few  
    inference operations. This is useful to reduce the initial latency  
    when the model is first used.  
  
    :param None: The function does not take any parameters.  
    :rtype: None: The function does not return any value.  
    :logs: Loading and preheating status and times.  
    """  
    logger.info(f" | ##################################################### | ")  
    logger.info(f" | Start to loading default model. | ")  
    # load model  
    default_model = "indextts"  
    model.load_model(default_model)  # Directly load the default model  
    logger.info(f" | Default model {default_model} has been loaded successfully. | ")  
    # preheat  
    logger.info(f" | Start to preheat model. | ")  
    start = time.time()  
    model.preload()  
    end = time.time()  
    logger.info(f" | Preheat model has been completed in {end - start:.2f} seconds. | ")  
    logger.info(f" | ##################################################### | ")  
    delete_old_audio_files()  
    
@app.get("/get_current_tts_model")  
async def get_current_tts_model():
    """
    Get the currently loaded TTS model information.
    
    This endpoint returns information about the currently active
    TTS model being used for audio generation.
    
    Returns:
    --------
    BaseResponse
        Response containing the current TTS model name and version.
    """
    logger.info(f" | ################# inference model ############################# | ")  
    logger.info(f" | current TTS model is {model.model_version} ")  
    logger.info(f" | ############################################################### | ")  
    return BaseResponse(message=f" | current TTS model is {model.model_version} | ", data=model.model_version)  

@app.get("/list_optional_items")  
async def list_optional_items():
    """  
    List the available TTS models that can be selected.  
  
    This endpoint provides information about all available TTS models
    that can be loaded and used for audio generation.
  
    Returns:
    --------
    BaseResponse
        Response containing a list of available TTS model names.
    """  
    logger.info(f" | ################# TTS model ############################# | ")  
    logger.info(f" | You can choose {MODEL_NAMES} | ")  
    logger.info(f" | ############################################################### | ")  
    return BaseResponse(message=f" | TTS model: You can choose {MODEL_NAMES} | ", data=MODEL_NAMES)  
  
@app.post("/change_tts_model")  
async def change_tts_model(model_name: str = Form(...)):  
    """  
    Change the active TTS model.  
  
    This endpoint allows users to switch between different available
    TTS models for audio generation.
      
    Parameters:
    -----------
    model_name : str
        The name of the TTS model to switch to (case-insensitive).
        
    Returns:
    --------
    BaseResponse
        Response indicating success or failure of the model change operation.
    """  
    # Convert the model name to lowercase for case-insensitive comparison
    model_name = model_name.lower()  
  
    # Check if the requested model is supported
    if model_name in MODEL_NAMES:  
        # Change the TTS model  
        model.change_tts_model(model_name)  
        logger.info(f" | TTS model '{model_name}' has been changed successfully. | ") 
        return BaseResponse(message=f" | TTS model '{model_name}' has been changed successfully. | ", data=None)  
    else:   
        logger.error(f" | TTS model '{model_name}' is not supported. | ")  
        return BaseResponse(message=f" | TTS model '{model_name}' is not supported. | ", data=None)

@app.post("/generate_audio")
def generate_audio(
    quality_first: bool = Form(True),
    audio_prompt: UploadFile = File(...),
    text_data: str = Form(...),
    max_text_tokens_per_sentence: int = Form(100), 
    sentences_bucket_max_size: int = Form(4)
):
    """
    Generate audio using text-to-speech with an audio prompt.
    
    This endpoint accepts an audio prompt file and text data to generate
    synthesized speech audio. The function validates input formats, processes
    the text using the loaded TTS model, and returns the generated audio file.
    
    Parameters:
    -----------
    quality_first : bool, default=True
        Whether to prioritize audio quality over generation speed.
    audio_prompt : UploadFile
        The reference audio file (WAV or MP3 format) used as a prompt for voice cloning.
    text_data : str
        The text content to be converted to speech.
    max_text_tokens_per_sentence : int, default=100
        Maximum number of tokens per sentence for text processing.
    sentences_bucket_max_size : int, default=4
        Maximum number of sentences to process in each batch.
    
    Returns:
    --------
    FileResponse or BaseResponse
        - On success: Returns the generated audio file as a WAV file download
        - On failure: Returns a BaseResponse with error status and message
    
    Raises:
    -------
    HTTPException
        When unsupported audio format is uploaded or required data is missing.
    
    Notes:
    ------
    - Supported audio formats: WAV, MP3
    - Generated audio files are automatically cleaned up after 24 hours
    - The function uses threading for time management and inference processing
    - If inference exceeds the time limit, the process will be stopped automatically
    """
    total_start = time.time()
    if audio_prompt.content_type not in ["audio/wav", "audio/mpeg", "audio/mp3"]:
        raise BaseResponse(message=" | Unsupported audio format. Please upload a WAV or MP3 file. | ", data=None)

    if text_data is None or text_data.strip() == "":
        raise BaseResponse(message=" | Text data is required. | ", data=None)
    
    # Save the uploaded audio file  
    times = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  
    file_name = times + ".wav"  
    audio_buffer = f"audio/{file_name}"  
    with open(audio_buffer, 'wb') as f:  
        f.write(audio_prompt.file.read()) 
    output_path = f"audio/{times}_output.wav"

    # Check if the audio file exists  
    if not os.path.exists(audio_buffer):  
        logger.error(f" | The audio file {file_name} does not exist. | ")
        return BaseResponse(status="FAILED", message=" | The audio file does not exist, please check the audio path. | ", data=None)

    # Check if the model has been loaded  
    if model.model_version is None:  
        return BaseResponse(status="FAILED", message=" | model haven't been load successful. may be out of memory please check again | ", data=None)  
  
    try:
        # Create a queue to hold the return value  
        result_queue = Queue()  
        # Create an event to signal stopping  
        stop_event = threading.Event()  
  
        # Create timing thread and inference thread  
        time_thread = threading.Thread(target=waiting_times, args=(stop_event, model, UPLINIT_TIME))  
        inference_thread = threading.Thread(target=text_to_speech, args=(model, audio_buffer, text_data, output_path, quality_first, result_queue, stop_event, max_text_tokens_per_sentence, sentences_bucket_max_size))  
  
        # Start the threads  
        time_thread.start()  
        inference_thread.start()  
  
        # Wait for timing thread to complete and check if the inference thread is active to close  
        time_thread.join()  
        stop_thread(inference_thread)  
  
        # Remove the audio buffer file
        os.remove(audio_buffer)
  
        # Get the result from the queue  
        if not result_queue.empty():  
            audio_path, rtf, generate_time = result_queue.get()  
            total_end = time.time()
            logger.info(f" | Audio path: {audio_path} | RTF: {rtf} | Generate time: {generate_time} | Total time: {total_end - total_start} | ")
            return FileResponse(audio_path, media_type='audio/wav', filename=f"{times}_output.wav") 
        else:
            logger.info(f" | Inference has exceeded the upper limit time and has been stopped. | ")
            return BaseResponse(status="FAILED", message=" |Inference has exceeded the upper limit time and has been stopped. | ", data=None)
    except Exception as e:  
        logger.error(f'inference() error: {e}')  
        return BaseResponse(status="FAILED", message=f" | inference() error: {e} | ", data=None)  
  
    # Clean up audio files  
def delete_old_audio_files():  
    """  
    Delete audio files older than 24 hours from the audio directory.
    
    This function performs cleanup by removing old audio files to prevent
    disk space accumulation. It preserves the 'test.wav' file if present.
    
    Parameters:
    -----------
    None
    
    Returns:
    --------
    None
    
    Notes:
    ------
    - Files older than 24 hours are automatically deleted
    - The 'test.wav' file is always preserved
    - Deletion events are logged for monitoring
    """  
    current_time = time.time()  
    audio_dir = "./audio"  
    for filename in os.listdir(audio_dir):  
        if filename == "test.wav":  # Preserve the test audio file
            continue  
        file_path = os.path.join(audio_dir, filename)  
        if os.path.isfile(file_path):  
            file_creation_time = os.path.getctime(file_path)  
            # Delete files older than 24 hours (86400 seconds)
            if current_time - file_creation_time > 24 * 60 * 60:  
                os.remove(file_path)  
                logger.info(f" | Deleted old file: {file_path} | ")  
  
def schedule_daily_task(stop_event):
    """
    Background task scheduler for daily maintenance operations.
    
    This function runs continuously and performs daily cleanup tasks
    at midnight (00:00). It can be stopped using the provided event.
    
    Parameters:
    -----------
    stop_event : threading.Event
        Event object used to signal when the task should stop.
        
    Returns:
    --------
    None
    """
    while not stop_event.is_set():  
        if local_now.hour == 0 and local_now.minute == 0:  
            delete_old_audio_files()  
            time.sleep(60)  # Prevent multiple triggers within the same minute
        time.sleep(1)  
  
# Start daily task scheduling  
service_stop_event = Event()  
task_thread = Thread(target=schedule_daily_task, args=(service_stop_event,))  
task_thread.start()  
  
@app.on_event("shutdown")  
def shutdown_event():
    """
    Application shutdown event handler.
    
    This function is called when the FastAPI application is shutting down.
    It ensures that background tasks are properly stopped and resources
    are cleaned up.
    
    Returns:
    --------
    None
    """
    service_stop_event.set()  
    task_thread.join()  
    logger.info(" | Scheduled task has been stopped. | ")  
  
if __name__ == "__main__":  
    port = int(os.environ.get("PORT", 80))  
    uvicorn.config.LOGGING_CONFIG["formatters"]["default"]["fmt"] = "%(asctime)s [%(name)s] %(levelprefix)s %(message)s"  
    uvicorn.config.LOGGING_CONFIG["formatters"]["access"]["fmt"] = '%(asctime)s [%(name)s] %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'  
    uvicorn.run(app, log_level='info', host='0.0.0.0', port=port)
