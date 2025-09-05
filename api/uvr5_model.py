import os  
import gc  
import sys
import time  
import torch
import logging  
import librosa
import traceback

# Import constants for model paths and names
from lib.constant import UVR5_ModelPath, DENOISE_MODEL_NAMES, DEREVERB_MODEL_NAMES

# Add current directory to path for importing VRSeparator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uvr5.vr_separator import VRSeparator
  
# Initialize logger
logger = logging.getLogger(__name__)  
  
# Configure logging setup (if not already configured)  
if not logger.handlers:  
    log_format = "%(asctime)s - %(message)s"  
    log_file = "logs/app.log"  
    logging.basicConfig(level=logging.INFO, format=log_format)  
  
    # Create file handler for logging to file
    file_handler = logging.handlers.RotatingFileHandler(  
        log_file, maxBytes=10*1024*1024, backupCount=5  
    )  
    file_handler.setFormatter(logging.Formatter(log_format))  
  
    # Create console handler for logging to console
    console_handler = logging.StreamHandler()  
    console_handler.setFormatter(logging.Formatter(log_format))  
  
    # Add handlers to logger
    logger.addHandler(file_handler)  
    logger.addHandler(console_handler)  
  
# Set logger level and prevent propagation
logger.setLevel(logging.INFO)  
logger.propagate = False  

class Uvr5_Model:
    """
    UVR5 Audio Separation Model Manager
    
    This class manages both denoising and dereverb models for audio separation.
    It provides functionality to load different UVR5 models and process audio files
    with real-time factor (RTF) calculation.
    
    Attributes:
        models_path: Path manager for UVR5 model files
        device: Computing device ("cpu" or "cuda")
        denoise_model: VRSeparator instance for denoising
        dereverb_model: VRSeparator instance for dereverberation
        denoise_model_version: Currently loaded denoise model name
        dereverb_model_version: Currently loaded dereverb model name
        is_half: Whether to use half precision (FP16)
        agg: Default separation strength (0-100)
    """
    
    def __init__(self):  
        """Initialize the UVR5 Model class with default attributes."""  
        self.models_path = UVR5_ModelPath()  
        self.device = "cuda" if torch.cuda.is_available() else "cpu"  
        
        # Model instances
        self.denoise_model = None  
        self.denoise_model_version = None  
        self.dereverb_model = None  
        self.dereverb_model_version = None  
        
        # Model configuration
        self.is_half = False  # Use half precision to save memory
        self.agg = 10  # Default separation strength (0-100)
        
        logger.info(f" | UVR5 Model initialized - Device: {self.device} | ")
        
    def load_model(self, models_name):  
        """
        Load the specified model based on the model's name.
        
        This method automatically determines whether to load a denoise or dereverb model
        based on the model name, releases any previously loaded model of the same type,
        and initializes a new VRSeparator instance.
        
        Args:
            models_name (str): Name of the model to load. Must be in DENOISE_MODEL_NAMES 
                             or DEREVERB_MODEL_NAMES
        
        Returns:
            None: Logs success/failure status
        """  
        start = time.time()  
        try:  
            # Check model type and release old model resources  
            if models_name in DENOISE_MODEL_NAMES:
                self._release_model(model_type="denoise")
                self.denoise_model_version = models_name
                # Initialize denoise model with VRSeparator
                self.denoise_model = VRSeparator(
                    model_path=self.models_path.__getattribute__(models_name.upper()),
                    device=self.device,
                    is_half=self.is_half,
                    agg=self.agg
                )
            elif models_name in DEREVERB_MODEL_NAMES:
                self._release_model(model_type="dereverb")
                self.dereverb_model_version = models_name
                # Initialize dereverb model with VRSeparator
                self.dereverb_model = VRSeparator(
                    model_path=self.models_path.__getattribute__(models_name.upper()),
                    device=self.device,
                    is_half=self.is_half,
                    agg=self.agg
                )
            else:
                logger.error(f' | load_model() unknown model name: {models_name} | ')
                return
            
            # Log successful loading with timing
            end = time.time()  
            logger.info(f" | Model '{models_name}' loaded in {end - start:.2f} seconds. | ")  
        except Exception as e:  
            # Clear model version on failure
            if models_name in DENOISE_MODEL_NAMES:
                self.denoise_model_version = None  
            elif models_name in DEREVERB_MODEL_NAMES:
                self.dereverb_model_version = None
            logger.error(f' | load_model() models_name: {models_name} error: {e} | ')  
  
    def _release_model(self, model_type="denoise"):  
        """
        Release the resources occupied by the current model.
        
        This method safely releases memory and GPU resources used by the specified
        model type. It performs garbage collection and clears CUDA cache if available.
        
        Args:
            model_type (str): Type of model to release ("denoise" or "dereverb")
        
        Returns:
            None: Logs the release status
        """  
        if model_type == "denoise" and self.denoise_model is not None:  
            del self.denoise_model  
            gc.collect()  # Force garbage collection
            self.denoise_model = None  
            torch.cuda.empty_cache()  # Clear GPU memory cache
            logger.info(" | Previous denoise model resources have been released. | ")
        elif model_type == "dereverb" and self.dereverb_model is not None:  
            del self.dereverb_model  
            gc.collect()  # Force garbage collection
            self.dereverb_model = None  
            torch.cuda.empty_cache()  # Clear GPU memory cache
            logger.info(" | Previous dereverb model resources have been released. | ")


    def process(self, audio_path, output_path=None, model_type="denoise"):
        """
        Process the audio file using the specified model type.
        
        This method performs audio separation using either denoise or dereverb models,
        calculates processing time and Real-Time Factor (RTF), and returns the results.
        
        RTF (Real-Time Factor) indicates processing speed relative to audio duration:
        - RTF < 1.0: Faster than real-time (e.g., RTF=0.5 means 2x faster)
        - RTF = 1.0: Real-time processing
        - RTF > 1.0: Slower than real-time (e.g., RTF=2.0 means 2x slower)
        
        Args:
            audio_path (str): Path to the input audio file
            output_path (str): Directory path for output files. If None, uses same directory as input file.
            model_type (str): Model type to use ("denoise" or "dereverb")
        
        Returns:
            tuple: (vocal_path, rtf, processing_time) on success,
                   (None, None, None) on failure
                   - vocal_path (str): Path to the processed vocal audio file
                   - rtf (float): Real-Time Factor, None if audio duration unknown
                   - processing_time (float): Total processing time in seconds
        """
        start_time = time.time()
        try:
            # Set default output path if not provided
            if output_path is None:
                output_path = os.path.dirname(audio_path)
                
            # Select the appropriate model based on type
            if model_type == "denoise":
                if self.denoise_model is None:
                    logger.error(" | Denoise model not loaded | ")
                    return None, None, None
                separator = self.denoise_model
            elif model_type == "dereverb":
                if self.dereverb_model is None:
                    logger.error(" | Dereverb model not loaded | ")
                    return None, None, None
                separator = self.dereverb_model
            else:
                logger.error(f" | Unknown model type: {model_type} | ")
                return None, None, None
            
            # Get audio duration for RTF calculation
            try:
                audio_duration = librosa.get_duration(filename=audio_path)
            except Exception as e:
                logger.warning(f" | Could not get audio duration: {e} | ")
                audio_duration = None
            
            # Perform audio separation
            vocal_path, instrument_path = separator.separate_audio(
                input_path=audio_path,
                output_dir=output_path,
                format="wav"
            )
            
            # Calculate processing time and RTF
            end_time = time.time()
            processing_time = end_time - start_time
            
            # Calculate and log RTF if audio duration is available
            if audio_duration and audio_duration > 0:
                rtf = processing_time / audio_duration
            else:
                rtf = None
            
            return vocal_path, rtf, processing_time
            
        except Exception as e:
            logger.error(f' | process() error: {e} | ')
            traceback.print_exc()  # Print full stack trace for debugging
            return None, None, None

