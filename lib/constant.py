from pydantic import BaseModel
from enum import Enum

#############################################################################
class ModelPath(BaseModel):
    INDEXTTS: str = "/mnt/models/IndexTTS/"
    INDEXTTS_15: str = "/mnt/models/IndexTTS-1.5/"
    
class UVR5_ModelPath(BaseModel):
    """模型路徑配置"""
    HP2: str = "/mnt/models/HP2_all_vocals.pth"
    HP3: str = "/mnt/models/HP3_all_vocals.pth"
    HP5: str = "/mnt/models/HP5_only_main_vocal.pth"
    VR_DEECHOAGGRESIVE: str = "/mnt/models/VR-DeEchoAggressive.pth"
    VR_DEECHODEREVERB: str = "/mnt/models/VR-DeEchoDeReverb.pth"
    VR_DEECHONORMAL: str = "/mnt/models/VR-DeEchoNormal.pth"


MODEL_NAMES = ["indextts", "indextts_15"]
DENOISE_MODEL_NAMES = ["hp2", "hp3", "hp5"]
DEREVERB_MODEL_NAMES = ["vr_deechoaggresive", "vr_deechonormal", "vr_deechodereverb"]

#############################################################################

# The max waiting time (if over the time will stop it)
UPLINIT_TIME = 30
# The max processing time for each audio file
UVR5_UPROCESS_TIME = 10

#############################################################################

class TTSModel(str, Enum):
    indextts = "indextts"
    indextts_15 = "indextts_15"
    
class PreprocessModel(str, Enum):
    hp2 = "hp2"
    hp3 = "hp3"
    hp5 = "hp5"
    vr_deechoaggresive = "vr_deechoaggresive"
    vr_deechonormal = "vr_deechonormal"
    vr_deechodereverb = "vr_deechodereverb"

# Define preprocessing type enum for API documentation and validation
class PreprocessType(str, Enum):
    denoise = "denoise"
    dereverb = "dereverb"
    

    
    