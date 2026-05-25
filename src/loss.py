import numpy as np
def cross_entropy_loss(probs, y):
   loss = -np.sum(y * np.log(probs + 1e-8)) / y.shape[0]
   return loss
