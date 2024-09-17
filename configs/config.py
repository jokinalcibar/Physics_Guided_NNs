# Configuration Management
# Add configurations for managing paths, model parameters, and experiment setups here

################################
############ MLFLOW ############
################################

# URI for accessing MLflow tracking server where experiments are logged
remote_server_uri = "./results/mlruns"

# Name to register trained model under in MLflow or similar system
registered_model_name = "xxx_Models"

# Name for the MLflow run, used for logging purposes
mlflow_run_name = "xxx"


# model artifact paths
checkpoint_path = "./results/model_artifact/Checkpoints/model.ckpt"
ckpt_path = "./results/model_artifact/Checkpoints"
history_path = "./results/model_artifact/History/training_history.pkl"
his_path = "./results/model_artifact/History"
data_path = "./results/model_artifact/Data"
models_path = "./results/model_artifact/Model"

# Path to save output images from analyses or model results
img_path = "./results/experiment/img"

# Path to store various result files
results_path = "./results/experiment"
model_artifacts_path = "./results/model_artifact"


#################################
############ Dataset ############
#################################

# Path for the dataset used in the project
euler_dataset_path = "data/raw/euler_data"
runge_dataset_path = "data/raw/runge_kutta_data"
