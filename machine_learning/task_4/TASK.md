# Collaborative filtering
Your task is to assign movie recomendations using collaborative filtering algorithm presented during the lecture. As a result you should submit the following files:

- submission.csv
- code.zip
- The submission.csv file should correspond with task.csv, but all the NULL values should be replaced by predicted movie evaluation values (0, 1, 2, 3, 4 or 5). The code.zip file should contain soruce code and resources used to generate submission.csv file basing on training data.

Hints:

- In one optimization step either both features and parameters can be updated together or alternately.
- To avoid overfitting and underfitting the dimension of feature space must be properly selected or, assuming high enough dimension, the regularization of both features and parameters may be used.
- Mean normalization (subtraction of average movie evaluation) can be considered.
- To assess the generalizing abilities of the considered method (e.g. select hyperparameters), validation or cross-validation procedures should be used.
