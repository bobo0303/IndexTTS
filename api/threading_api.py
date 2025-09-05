import os
import time
import logging  
import threading  
import ctypes  
  
logger = logging.getLogger(__name__)  
  
def text_to_speech(model, audio_buffer, text_data, output_path, quality_first, result_queue, stop_event, max_text_tokens_per_sentence, sentences_bucket_max_size):  
    """  
    Transcribe and translate an audio file, then store the results in a queue.  
  
    :param model: The model used for transcription and translation.  
    :param audio_file_path: str  
        The path to the audio file to be processed.  
    :param result_queue: Queue  
        The queue to store the results.  
    :param ori: str  
        The original language of the audio.  
    :param tar: str  
        The target language for translation.  
    :param stop_event: threading.Event  
        The event used to signal stopping.  
    """  
    
    try:
        start = time.time()
        if quality_first:
            audio, rtf = model.infer(audio_prompt=audio_buffer, text=text_data, output_path=output_path)
        else:
            audio, rtf = model.infer_fast(audio_prompt=audio_buffer, text=text_data, output_path=output_path, max_text_tokens_per_sentence=max_text_tokens_per_sentence, sentences_bucket_max_size=sentences_bucket_max_size)
        end = time.time()
        result_queue.put((audio, rtf, end-start))  
    except Exception as e:  
        logger.error(f" | Error occurred during text-to-speech: {e} | ")
    stop_event.set()  # Signal to stop the waiting thread  
    
def preprocess(uvr5_model, audio, result_queue, stop_event, denoise, dereverb):
    """
    Process audio using UVR5 model for denoising or dereverberation.
    
    :param uvr5_model: The UVR5 model instance used for processing.
    :param audio: str
        The path to the input audio file.
    :param result_queue: Queue
        The queue to store the results.
    :param stop_event: threading.Event
        The event used to signal stopping.
    :param denoise: bool
        Whether to apply denoising (vocal separation).
    :param dereverb: bool
        Whether to apply dereverberation.
    """
    try:
        # Determine output directory from input file path
        output_dir = os.path.dirname(audio)
        processed_audio_path = None
        rtf = None
        processing_time = None
        
        if denoise:
            processed_audio_path, rtf, processing_time = uvr5_model.process(audio, output_path=output_dir, model_type="denoise")
        elif dereverb:
            processed_audio_path, rtf, processing_time = uvr5_model.process(audio, output_path=output_dir, model_type="dereverb")
        
        result_queue.put((processed_audio_path, rtf, processing_time))  
    except Exception as e:  
        logger.error(f" | Error occurred during audio preprocessing: {e} | ")
        result_queue.put((None, None, None))
    stop_event.set()  # Signal to stop the waiting thread  
  
def _get_thread_id(thread):  
    """  
    Get the thread ID of a given thread.  
  
    :param thread: threading.Thread  
        The thread whose ID is to be retrieved.  
    :return: int  
        The ID of the thread.  
    """  
    if not thread.is_alive():  
        return None  
    for tid, tobj in threading._active.items():  
        if tobj is thread:  
            return tid  
    logger.debug(" | Could not determine the thread ID | ")  
    raise AssertionError(" | Could not determine the thread ID | ")  
  
def stop_thread(thread):  
    """  
    Stop a given thread.  
  
    :param thread: threading.Thread  
        The thread to be stopped.  
    """  
    thread_id = _get_thread_id(thread)  
    if thread_id is not None:  
        res = ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(thread_id), ctypes.py_object(SystemExit))  
        if res == 0:  
            logger.debug(" | Invalid thread ID | ")  
            raise ValueError(" | Invalid thread ID | ")  
        elif res != 1:  
            ctypes.pythonapi.PyThreadState_SetAsyncExc(thread_id, 0)  
            logger.debug(" | PyThreadState_SetAsyncExc failed | ")  
            raise SystemError(" | PyThreadState_SetAsyncExc failed | ")  
  
def waiting_times(stop_event, model, times):  
    """  
    Wait for a specified amount of time or until an event is set.  
  
    :param stop_event: threading.Event  
        The event used to signal stopping.  
    :param model: The model whose processing state is to be updated.  
    :param times: float  
        The amount of time to wait.  
    """  
    stop_event.wait(times)  # Wait for the event or timeout  
    model.processing = False  