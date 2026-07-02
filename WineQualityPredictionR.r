# loading the required packages for the project
library(rpart)
library(rpart.plot)
library(ggplot2)
library(gridExtra)
library(GGally)
library(caret)
library(mgcv)
library(Metrics)
library(rsq)


#downloading file from the website:
fileURL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv'

#extracting only data for red wine
red_wine = read.csv(fileURL, header = T, sep = ";")

# Create a folder to save plots for the README / results showcase
dir.create("plots", showWarnings = FALSE)

#Extracting details of the red wine dataset
names(red_wine)
dim(red_wine)
str(red_wine)

#Observe the dataset
if (interactive()) View(red_wine)  # View() only works in interactive R sessions (e.g. RStudio)
sum(is.null(red_wine))
summary(red_wine)


#View the quality in wines
quality_dist_plot <- ggplot( data = red_wine, aes(x = quality)) +
  geom_bar(color="white", fill="dodgerblue")+
  ggtitle('Quality distribution')+
  xlab('Quality')+
  theme(plot.title = element_text(size=12))
quality_dist_plot
ggsave("plots/quality_distribution.png", quality_dist_plot, width = 6, height = 4)

#To view histogram for each variable

draw_hist <- function(dataframe, variable)
{
  # Save histogram definition to the plot variable
  plot <- ggplot(data = dataframe, aes(x = variable)) + 
    geom_histogram(color = 'black', fill = '#099DD9') +
    xlab(deparse(substitute(variable)))
  return(plot)
}

# Build a matrix of small histograms with 3 columns
# using customly defined draw_hist() function
grid.arrange(draw_hist(red_wine, fixed.acidity),
             draw_hist(red_wine, volatile.acidity),
             draw_hist(red_wine, citric.acid),
             draw_hist(red_wine, residual.sugar),
             draw_hist(red_wine, chlorides),
             draw_hist(red_wine, free.sulfur.dioxide),
             draw_hist(red_wine, total.sulfur.dioxide),
             draw_hist(red_wine, density),
             draw_hist(red_wine, pH),
             draw_hist(red_wine, sulphates),
             draw_hist(red_wine, alcohol),
             draw_hist(red_wine, quality),
             ncol = 3)

#plot matrix to view correlation, and density across all attributes
ggpairs(red_wine, columns=c(1:11), 
        lower= list(continous=wrap("smooth", alpha=0.3, size=0.1)),
        upper = list(continous= wrap("cor", size=2.8)), 
        title="Relationship between different attributes")

#split data into train, validate and test, with 80% for training, and 20% for test,
#cross validation will be applied on the models
set.seed(1)
n <-dim(red_wine)[1]
train_index <- sample(1:n, 0.8*n)
train_data <- red_wine[train_index,]
test_data <- red_wine[-train_index,]

dim(test_data)
dim(train_data)
#########################
#Building a full regression tree 
full_tree_model <- rpart(quality ~ ., data=train_data, cp=0)
summary(full_tree_model)
rpart.plot(full_tree_model, digits = 3)
printcp(full_tree_model)
plotcp(full_tree_model)
best_cp_full <- full_tree_model$cptable[which.min(full_tree_model$cptable[,"xerror"]),"CP"]
best_cp_full

full_tree_model_prune <- prune(full_tree_model, cp = best_cp_full)
summary(full_tree_model_prune)
rpart.plot(full_tree_model_prune, digits = 3)
printcp(full_tree_model_prune)
plotcp(full_tree_model_prune)


#Building a default regression tree
tree_model <- rpart(quality ~ ., data=train_data)
summary(tree_model)
rpart.plot(tree_model, digits = 3)
printcp(tree_model)
plotcp(tree_model)
best_cp_default <- tree_model$cptable[which.min(tree_model$cptable[,"xerror"]),"CP"]
best_cp_default


control <- trainControl(method = "repeatedcv", number = 10, repeats = 5)
grid <- expand.grid(.cp = seq(0.001, 0.1, by = 0.001))
cp_model <- train(quality ~., data = train_data, method = "rpart", trControl = control, tuneGrid = grid)
cp_model


tree_model_prune <- prune(tree_model, cp = best_cp_default)
summary(tree_model_prune)
rpart.plot(tree_model_prune, digits = 3)
printcp(tree_model_prune)
plotcp(tree_model_prune)

#Make predictions on these model for comparison:
tree_pred_prune <- predict(tree_model_prune, newdata=test_data)
summary(tree_pred_prune)

tree_pred_cp <- predict(cp_model, newdata=test_data)
summary(tree_pred_cp)

full_tree_pred_prune <- predict(full_tree_model_prune, newdata = test_data)
summary(full_tree_pred_prune)

#Creating dataset for the test
y_test <- test_data$quality
X_test <- test_data[, !colnames(test_data) %in% c("quality")]


#Calculating RMSE, MAE and Corr on these models
rmse(y_test, tree_pred_prune)
rmse(y_test, tree_pred_cp)
rmse(y_test, full_tree_pred_prune)

cor(tree_pred_prune, y_test)
cor(tree_pred_cp, y_test)
cor(full_tree_pred_prune, y_test)



mae(tree_pred_prune, y_test)
mae(tree_pred_cp, y_test)
mae(full_tree_pred_prune, y_test)


# Creating dataset for prediction plots (regression tree)
pred_df_rt <- data.frame(y_test = y_test, pred = tree_pred_cp)

# plot the predicted values against the true values
rt_pred_plot <- ggplot(pred_df_rt, aes(y_test, pred)) + geom_point() + geom_abline(intercept = 0, slope = 1) + 
  ggtitle("Predicted vs True Values (Regression Tree)") + xlab("True Values") + ylab("Predicted Values")
rt_pred_plot
ggsave("plots/regression_tree_predicted_vs_true.png", rt_pred_plot, width = 6, height = 4)

# plot the residuals
rt_resid_plot <- ggplot(pred_df_rt, aes(pred, y_test - pred)) + geom_point() + 
  ggtitle("Residual Plot (Regression Tree)") + xlab("Predicted Values") + ylab("Residuals")
rt_resid_plot
ggsave("plots/regression_tree_residuals.png", rt_resid_plot, width = 6, height = 4)

#GAM implementation


# Specify the response and predictor variables
y_train <- train_data$quality
X_train <- train_data[, !colnames(train_data) %in% c("quality")]

gam_model1 <- gam(y_train ~ s(alcohol)  , data = X_train)
gam_model2 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity), data=X_train)
anova(gam_model1, gam_model2)

gam_model3 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity) +s(sulphates), data=X_train)
anova(gam_model2, gam_model3)

gam_model4 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                  +s(sulphates) +s(chlorides), data=X_train)
anova(gam_model3, gam_model4)

gam_model5 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                  +s(sulphates) +s(chlorides) +s(citric.acid)
                  , data=X_train)
anova(gam_model4, gam_model5)

gam_model6 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                  +s(sulphates) +s(chlorides) +s(citric.acid)
                  +s(total.sulfur.dioxide), data=X_train)
anova(gam_model5, gam_model6)

gam_model7 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                  +s(sulphates) +s(chlorides) +s(citric.acid)
                  +s(total.sulfur.dioxide) +s(free.sulfur.dioxide), data=X_train)
anova(gam_model6, gam_model7)

gam_model8 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                  +s(sulphates) +s(chlorides) +s(citric.acid)
                  +s(total.sulfur.dioxide) +s(free.sulfur.dioxide)
                  +s(fixed.acidity), data=X_train)
anova(gam_model7, gam_model8)

gam_model9 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                  +s(sulphates) +s(chlorides) +s(citric.acid)
                  +s(total.sulfur.dioxide) +s(free.sulfur.dioxide)
                  +s(fixed.acidity) +s(residual.sugar), data=X_train)
anova(gam_model8, gam_model9)

gam_model10 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                  +s(sulphates) +s(chlorides) +s(citric.acid)
                  +s(total.sulfur.dioxide) +s(free.sulfur.dioxide)
                  +s(fixed.acidity) +s(residual.sugar)
                  +s(pH), data=X_train)
anova(gam_model9, gam_model10)



gam_model11 <- gam(y_train ~ s(alcohol)+ s(volatile.acidity)
                   +s(sulphates) +s(chlorides) +s(citric.acid)
                   +s(total.sulfur.dioxide) +s(free.sulfur.dioxide)
                   +s(fixed.acidity) +s(residual.sugar)
                   +s(pH) +s(density), data=train_data)
anova(gam_model1,gam_model2, gam_model3, gam_model4,
      gam_model5, gam_model6, gam_model7, gam_model8, 
      gam_model9, gam_model10, gam_model11)

# Perform 10-fold cross-validation on the model

cv_method <- trainControl(method = "cv", number = 10)

cv_result <- train(quality ~ ., data = train_data, 
                   method = "gam", trControl = cv_method)
summary(cv_result)



#Predict on test data
gam_pred <- predict(gam_model11, newdata = X_test)
gam_pred_cv <- predict(cv_result, newdata = X_test)

summary(gam_pred)
summary(gam_pred_cv)

# evaluate the model on test data
rmse(y_test, gam_pred)
rmse(y_test, gam_pred_cv)

cor(gam_pred, y_test)
cor(gam_pred_cv, y_test)

mae(y_test, gam_pred_cv)
mae(y_test, gam_pred)


pred_df_gam <- data.frame(y_test = y_test, pred = gam_pred)
# plot the predicted values against the true values
gam_pred_plot <- ggplot(pred_df_gam, aes(y_test, pred)) + geom_point() + geom_abline(intercept = 0, slope = 1) + 
  ggtitle("Predicted vs True Values (GAM)") + xlab("True Values") + ylab("Predicted Values")
gam_pred_plot
ggsave("plots/gam_predicted_vs_true.png", gam_pred_plot, width = 6, height = 4)

# plot the residuals
gam_resid_plot <- ggplot(pred_df_gam, aes(pred, y_test - pred)) + geom_point() + 
  ggtitle("Residual Plot (GAM)") + xlab("Predicted Values") + ylab("Residuals")
gam_resid_plot
ggsave("plots/gam_residuals.png", gam_resid_plot, width = 6, height = 4)

###########

#Compare both models
metrics_df <- data.frame(model = c("GAM", "Regression Tree"),
                         rmse = c(rmse(y_test, gam_pred), rmse(y_test, tree_pred_cp)),
                         mae = c(mae(y_test, gam_pred), mae(y_test, tree_pred_cp)),
                         cor = c(cor(gam_pred, y_test), cor(tree_pred_cp, y_test)))

metrics_df


# generate new data
new_data <- data.frame(alcohol = 8, volatile.acidity = 0.7, sulphates = 0.6, chlorides = 0.1, citric.acid = 0.2, total.sulfur.dioxide = 40, fixed.acidity = 7.5, free.sulfur.dioxide = 20, residual.sugar = 1, pH = 3.5, density = 0.99)

# predict quality using the two models
pred_quality_gam <- predict(gam_model11, newdata = new_data)
pred_quality_tree_cp <- predict(cp_model, newdata = new_data)
pred_quality_gam
pred_quality_tree_cp

###########
# Conclusion
###########
# Comparing the models on RMSE, MAE, and correlation (see metrics_df above),
# the model with the lower RMSE/MAE and higher correlation is the better
# performer on unseen test data. Update this note with your actual result,
# e.g.:
# "The GAM model outperformed the regression tree, achieving a lower RMSE
#  and higher correlation with true wine quality scores, suggesting that
#  smooth non-linear relationships (e.g. between alcohol content and
#  quality) capture the data's structure better than a tree-based split."
print(metrics_df)