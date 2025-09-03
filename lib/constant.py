from pydantic import BaseModel

#############################################################################
class ModelPath(BaseModel):
    IndexTTS: str = "/mnt/models/IndexTTS/"
    IndexTTS_15: str = "/mnt/models/IndexTTS-1.5/"

MODEL_NAMES = ["indextts", "indextts-1.5"]

#############################################################################

# The max waiting time (if over the time will stop it)
UPLINIT_TIME = 30

    
#############################################################################
