import os  
import gc  
import time  
import torch
import logging  

from api.indextts.infer import IndexTTS
from lib.constant import ModelPath
  
  
logger = logging.getLogger(__name__)  
  
# 配置日誌記錄器設置（如果尚未配置）  
if not logger.handlers:  
    log_format = "%(asctime)s - %(message)s"  
    log_file = "logs/app.log"  
    logging.basicConfig(level=logging.INFO, format=log_format)  
  
    # 創建文件處理器  
    file_handler = logging.handlers.RotatingFileHandler(  
        log_file, maxBytes=10*1024*1024, backupCount=5  
    )  
    file_handler.setFormatter(logging.Formatter(log_format))  
  
    # 創建控制台處理器  
    console_handler = logging.StreamHandler()  
    console_handler.setFormatter(logging.Formatter(log_format))  
  
    logger.addHandler(file_handler)  
    logger.addHandler(console_handler)  
  
logger.setLevel(logging.INFO)  
logger.propagate = False  

class Model:  
    def __init__(self):  
        """Initialize the Model class with default attributes."""  
        self.models_path = ModelPath()  
        # self.gemma_translator = Gemma4BTranslate()  
        self.device = "cuda" if torch.cuda.is_available() else "cpu"  
        self.model = None  
        self.model_version = None  
  
    def load_model(self, models_name):  
        """Load the specified model based on the model's name."""  
        start = time.time()  
        try:  
            # Release old model resources  
            self._release_model()  
            self.model_version = models_name  
            
            # Choose model weight  
            if models_name == "indextts":  
                self.model = IndexTTS(cfg_path=self.models_path.IndexTTS+"config.yaml", model_dir=self.models_path.IndexTTS, is_fp16=True, use_cuda_kernel=False)
            elif models_name == "indextts-1.5":  
                self.model = IndexTTS(cfg_path=self.models_path.IndexTTS_15+"config.yaml", model_dir=self.models_path.IndexTTS_15, is_fp16=True, use_cuda_kernel=False)
            end = time.time()  
            logger.info(f" | Model '{models_name}' loaded in {end - start:.2f} seconds. | ")  
        except Exception as e:  
            self.model_version = None  
            logger.error(f' | load_model() models_name: {models_name} error: {e} | ')  
  
    def _release_model(self):  
        """Release the resources occupied by the current model."""  
        if self.model is not None:  
            del self.model  
            gc.collect()  
            self.model = None  
            torch.cuda.empty_cache()  
            logger.info(" | Previous model resources have been released. | ")

    def preload(self, audio_prompt="audio/test.wav"):
        """Preload the prompt audio for faster inference."""
        if self.model is not None and os.path.isfile(audio_prompt):
            self.model.preload_audio_prompt(audio_prompt)
            logger.info(f" | Prompt audio '{audio_prompt}' preloaded | ")
        else:
            logger.warning(f" | model has not loaded or prompt audio '{audio_prompt}' not found | ")


    def infer(self, audio_prompt, text, output_path):
        """
        Run inference on the model with the given inputs.

        :param audio_prompt: The audio prompt to use for inference.
        :param text: The text to synthesize.
        :param output_path: The path to save the output audio.
        :param max_text_tokens_per_sentence: The maximum number of text tokens per sentence.
        :param sentences_bucket_max_size: The maximum size of the sentences bucket.
        :return: The synthesized audio and RTF.
        """
        if self.model is not None:
            return self.model.infer(audio_prompt=audio_prompt, text=text, output_path=output_path)
        else:
            logger.warning(" | Model is not loaded | ")
            return None, None

    def infer_fast(self, audio_prompt, text, output_path, max_text_tokens_per_sentence, sentences_bucket_max_size):
        """
        Run fast inference on the model with the given inputs.

        :param audio_prompt: The audio prompt to use for inference.
        :param text: The text to synthesize.
        :param output_path: The path to save the output audio.
        :param max_text_tokens_per_sentence: The maximum number of text tokens per sentence.
        :param sentences_bucket_max_size: The maximum size of the sentences bucket.
        :return: The synthesized audio and RTF.
        """
        if self.model is not None:
            return self.model.infer_fast(audio_prompt=audio_prompt, text=text, output_path=output_path,
                                          max_text_tokens_per_sentence=max_text_tokens_per_sentence,
                                          sentences_bucket_max_size=sentences_bucket_max_size)
        else:
            logger.warning(" | Model is not loaded | ")
            return None, None