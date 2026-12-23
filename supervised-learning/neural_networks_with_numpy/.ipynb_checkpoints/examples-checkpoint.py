import numpy as np
from sklearn.datasets import fetch_california_housing, make_circles, make_moons, load_digits
import matplotlib.pyplot as plt

import nn_numpy as nn

from nn_numpy.network import generate_params
from nn_numpy.utils import Normalizer, train_test_split, one_hot_encoding, print_acc
from nn_numpy.visualizers import visualize2D_bcl, visualize2D_reg, visualize_mcl, plot_image_grid

seed = 42

###################################################################################
#                                                                                 #
#                    EXAMPLE 1: Binary Classification                             #
#                                                                                 #
# The task is to differentiate points in the plane (sampled from two different    #
# circles or moons).                                                              #                                                         
###################################################################################

def classify_binary(task: str, seed: int | None = None) -> None:
    """
    Task can be either 'circles' or 'moons'.
    """
    if task == 'circles':
        # Generate data
        N = 1000
        X, y = make_circles(n_samples=N, factor=0.8, noise=0.05, random_state=seed)
        Y = y.reshape(-1, 1) # reshape to (N, 1)
    elif task == 'moons':
        # generate data (300 data point with a little noise)
        X, y = make_moons(n_samples=300, noise=0.2, random_state=seed)
        Y = y.reshape(-1, 1)  # reshape to (N, 1)

    X_train, Y_train, X_test, Y_test = train_test_split(X, Y, shuffle=False, seed=seed)
    
    # Initialization of Neural Network
    
    # Input (x_1,x_2) coordinates of a point in the plane (therefore input dimension is 2). We use three hidden layers 
    # of decreasing size. Output is a scalar between 0 and 1, so output dimension is 1.
    layer_dims = [2,30,20,12,1]
    weights, biases = generate_params(layer_dims, seed=seed)
    
    # Instantiate a neural network.
    cl_model = nn.NeuralNetwork(weights, 
                                           biases, 
                                           nn.relu, 
                                           nn.grad_relu, 
                                           nn.bce_loss, 
                                           nn.grad_bce_loss, 
                                           task='binary classification')

    # Performance before Training
    cl_model.evaluate(X_test,Y_test)
    
    # Training
    opt = nn.optimizers.SGDM(0.3)
    cl_model.train(X_train, Y_train, optimizer=opt, epochs=10000, lr=0.3, seed=seed)
    
    # Model Validation/ Performance after Training
    cl_model.evaluate(X_test,Y_test)
    
    # Visualization
    title = "The Circle Classification Problem" if task == "circles" else "The Moon Classification Problem" 
    visualize2D_bcl(X_test, Y_test, cl_model, title = title, filename =f"bcl_{task}.png")

    
###################################################################################
#                                                                                 #
#                EXAMPLE 2: Multiclass Classification                             #
#                                                                                 #
# The task is to classify images of digits ({0,1,....,9}) correctly.              #
###################################################################################




def classify_digits(seed: int | None = None):
    num_classes = 10

    digits, label =load_digits(n_class=num_classes, return_X_y=True)
    target = one_hot_encoding(num_classes, label)

    X_train, Y_train, X_test, Y_test = train_test_split(digits, target, shuffle = True, seed=seed)
    weights, biases = generate_params([64, 30, 32, 10], seed=seed)
    
    # Instantiate a neural network.
    cl_model = nn.NeuralNetwork(weights, 
                                           biases, 
                                           nn.relu, 
                                           nn.grad_relu, 
                                           nn.mce_loss, 
                                           nn.grad_mce_loss, 
                                           task='multiclass classification')

    # Performance before training and visualization
    cl_model.evaluate(X_test,Y_test)

    labels_true = np.argmax(Y_test, axis=1) 
    classes = np.arange(0,10)
    
    n_x = 5
    n_y = 5
    n = n_x*n_y
        
    Y_test_pred_pretrain = cl_model.forward(X_test)
    labels_pred_pretrain =  np.argmax(Y_test_pred_pretrain, axis=1)
    print_acc(labels_true, labels_pred_pretrain)
    plot_image_grid(X_test[0:n],
                    labels_true[0:n],
                    labels_pred_pretrain[0:n],
                    img_size= (8,8),
                    n_x = n_x, n_y = n_y,
                    title = 'Prediction before training', filename='mcl_pretrain.png')
    
    visualize_mcl(classes, labels_true, labels_pred_pretrain, "Confusion matrix before training")
            
    # Training
    opt = nn.optimizers.SGD(0.1)
    cl_model.train(X_train, Y_train, optimizer=opt, epochs=300, lr=0.1, seed=seed)
    
    # Model Validation and visuaization
    cl_model.evaluate(X_test,Y_test)
    
    Y_test_pred_posttrain = cl_model.forward(X_test)
    labels_pred_posttrain =  np.argmax(Y_test_pred_posttrain, axis=1)
    print_acc(labels_true, labels_pred_posttrain)
    plot_image_grid(X_test[0:n], labels_true[0:n],
                    labels_pred_posttrain[0:n],
                    img_size=(8,8),
                    n_x=n_x,
                    n_y=n_y,
                    title = 'Prediction after training', filename='mcl_posttrain.png')

    visualize_mcl(classes, labels_true, labels_pred_posttrain, "Confusion matrix after training")

###################################################################################
#                                                                                 #
#                         EXAMPLE 3: Regression                                   #
#                                                                                 #
# The task is to fit the graph of an unkonwn target function.                     #
###################################################################################
    
def fit_curve(target_fn, seed: int | None = None):
    
    rng = np.random.default_rng(seed)
    
    # generate data
    X = np.linspace(-1,1, 1001)[:, None]
    
    Y = target_fn(X) + rng.normal(loc = 0, scale = 0.1, size = X.shape)

    X_train, Y_train, X_test, Y_test = train_test_split(X, Y, seed=seed)
    
    # initialize model
    layer_dims = [1,32,16,1]
    weights, biases = generate_params(layer_dims, seed=seed)
    reg_model0 = nn.NeuralNetwork(weights, biases, nn.tanh, nn.grad_tanh, nn.mse_loss, nn.grad_mse_loss, 'regression')
    reg_model1 = reg_model0.copy()
    
    # Loss before training
    Y_pred_0 = reg_model0.forward(X_test)
    Loss_0 = nn.mse_loss(Y_test,Y_pred_0)
    print(f"Test MSE before training: {Loss_0:.4f}")
    
    # training
    reg_model1.train(X_train,Y_train, 3000, lr=0.1, seed=seed)
    order = np.argsort(X_test, axis=0)[:,0]
    X_test_sorted = X_test[order, 0][:, None]
    Y_test_sorted = Y_test[order]
    visualize2D_reg(X_test_sorted,Y_test_sorted, reg_model0, reg_model1, filename="reg_fit_curve.png")


###################################################################################
#                                                                                 #
#                         EXAMPLE 4: Regression                                   #
#                                                                                 #
# The task is to predict the median house value in California based on 8 features:#
#'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup',         #
#'Latitude' and 'Longitude'.                                                      # 
###################################################################################

def predict_house_value(seed: int | None = None) -> None:
    (features, house_val) = fetch_california_housing(return_X_y=True)
    hs_val = house_val.reshape(-1, 1)

    feat_train, hsval_train, feat_test, hsval_test = train_test_split(features, hs_val, seed=seed)

    normalizer_x = Normalizer()
    normalizer_y = Normalizer()

    feat_train_norm = normalizer_x.fit(feat_train).transform(feat_train)
    hsval_train_norm = normalizer_y.fit(hsval_train).transform(hsval_train)
    
    feat_test_norm = normalizer_x.transform(feat_test)
    hsval_test_norm = normalizer_y.transform(hsval_test)

    layer_dims = [8,256, 128, 64, 32, 1]
    weights, biases = generate_params(layer_dims, seed=seed)
    reg_model = nn.NeuralNetwork(weights, biases, nn.relu, nn.grad_relu, nn.mae_loss, nn.grad_mae_loss, task="regression")

    # Loss before training
    preds_test_pretrain = reg_model.forward(feat_test_norm)
    hsval_test_pred_pretrain = normalizer_y.inverse_transform(preds_test_pretrain) 
    mae_test_pretrain = np.mean(np.abs(hsval_test - hsval_test_pred_pretrain))
    print(f"Test MAE before Training:  {mae_test_pretrain:.4f}")
    #Loss_0 = nn.mse_loss(hsval_test_norm, preds_test_pretrain)
    # Training
    print("\n--- Regression (California Housing) ---")

    epochs_log, losses_log = reg_model.train(feat_train_norm, 
                                             hsval_train_norm, 
                                             epochs=300, lr=0.01, 
                                             batch_size = 64, 
                                             log_every=10,
                                             seed=seed)
    
    preds_train = normalizer_y.inverse_transform(reg_model.forward(feat_train_norm))
    preds_test = normalizer_y.inverse_transform(reg_model.forward(feat_test_norm))

    mae_train = np.mean(np.abs(hsval_train - preds_train))
    mae_test = np.mean(np.abs(hsval_test - preds_test))
    
    print(f"Train MAE:  {mae_train:.4f}")
    print(f"Test MAE:  {mae_test:.4f}")

    fig, ax = plt.subplots()
    ax.plot(epochs_log, losses_log)
    ax.set(xlabel="epochs", ylabel="MAE loss of normalized data", title="Training on Normalized Data")
    ax.set_facecolor('#f5f5f5')
    ax.legend(['Training loss'])
    plt.show()

if __name__ == "__main__":
    
    #classify_binary('moons', seed=seed)
    #classify_digits(seed=seed)
    
    # def target_fn(X:np.ndarray)-> np.ndarray:
    #     return np.sin(10*X)+4*np.cos(2*X)
    
    #fit_curve(target_fn, seed=seed)
    predict_house_value(seed=seed)
    
