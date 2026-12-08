-- Runs once, on first start of an empty data dir. POSTGRES_DB=mlflow is created by the image;
-- this adds the second database for the basic-auth user store. Owner = POSTGRES_USER (mlflow).
CREATE DATABASE mlflow_auth;
