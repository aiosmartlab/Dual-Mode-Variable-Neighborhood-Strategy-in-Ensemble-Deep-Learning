import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")  # expects subfolders per class
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


NUM_CLASSES = 9
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42


BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-4

IMG_SIZE_DEFAULT = (224, 224)   # ResNet50, DenseNet121, EfficientNetB0, VGG16, MobileNetV2
IMG_SIZE_INCEPTION = (299, 299) # InceptionV3

# Model names (keys used throughout the project)
MODEL_NAMES = [
    "ResNet50",
    "InceptionV3",
    "DenseNet121",
    "EfficientNetB0",
    "VGG16",
    "MobileNetV2",
]


AUGMENTATION_METHODS = [
    "rotation",
    "horizontal_flip",
    "vertical_flip",
    "zoom",
    "brightness",
    "contrast",
    "shear",
    "translation",
    "gaussian_noise",
]
NUM_AUG_METHODS = len(AUGMENTATION_METHODS)  # J

# VaNSAS common parameters
VANSAS_MAX_ITER = 30        # L – upper iteration limit
VANSAS_CR = 0.8             # crossover rate
VANSAS_F = 2.0              # differential evolution factor
VANSAS_NT = 500             # N_t – total number of augmented images per iteration

# pop-VaNSAS specific
POP_SIZE = 10               # number of solution vectors in population
POP_RHO = 0.5               # ρ factor
POP_GAMMA = 0.3             # γ factor for IB-5
POP_OMEGA = 0.7             # ω inertia weight for IB-6
POP_F1 = 1.5                # F1 for IB-6
POP_F2 = 1.5                # F2 for IB-6

# Quick-evaluation mode (fewer epochs for VaNSAS fitness eval)
VANSAS_EVAL_EPOCHS = 10     # reduced epochs when evaluating fitness inside VaNSAS

# Segmentation
SEG_IMG_SIZE = (256, 256)       # input size for segmentation models
SEG_BATCH_SIZE = 8
SEG_EPOCHS = 50
SEG_LEARNING_RATE = 1e-4
SEG_MODEL_NAMES = ["UNet", "MaskRCNN", "DeepLabV3Plus"]
NUM_SEG_MODELS = len(SEG_MODEL_NAMES)

# Mask directory (binary masks matching image names)
SEG_MASK_DIR = os.path.join(BASE_DIR, "masks")

# pop-VaNSAS for segmentation fusion
SEG_VANSAS_MAX_ITER = 20
SEG_VANSAS_EVAL_EPOCHS = 5
