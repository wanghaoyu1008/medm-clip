import numpy as np
import cv2

def reshape_image(image):
    """
    处理单通道256x256图像为3x224x224格式
    """
    image = np.squeeze(image)
    image_3ch = np.stack([image]*3, axis=-1)  # (256, 256, 3)
    resized = cv2.resize(image_3ch, (224, 224), interpolation=cv2.INTER_LINEAR)  # (224, 224, 3)
    final_image = resized.transpose(2, 0, 1)  # (3, 224, 224)
    return final_image.astype(image.dtype)