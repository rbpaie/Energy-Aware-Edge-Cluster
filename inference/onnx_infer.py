import onnxruntime as ort
import numpy as np

class ONNXModel:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def preprocess(self, img):
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0)
        return img

    def predict(self, img):
        x = self.preprocess(img)
        out = self.sess.run(None, {self.input_name: x})
        return out[0]
