# Facial Landmark Detection

**University of Sussex · Applied Machine Learning · May 2026**  
Overall coursework grade **85/100** across both tasks · Task 2 of 2

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) ![scikit-image](https://img.shields.io/badge/scikit--image-3977A6)

For the computer vision part of my second-year Applied Machine Learning coursework, I had to predict five points on a face from an image. I trained a Ridge regression model and a small convolutional neural network (CNN) to locate the eyes, the nose and both corners of the mouth.

Ridge worked very well with just **64 × 64 grayscale images**. It achieved the lowest mean validation error, even when I compared it with the CNN I built in PyTorch.

> 📄 **[Read my full coursework report!](report.pdf)** My detailed analysis starts in **Section 2, “Task 2: Face Alignment”**, at the bottom of page 6. The first part covers my separate NLP project [(sentiment analysis with noisy labels)](https://github.com/aybikemutlu/sentiment-analysis-with-noisy-labels)

## Where did the model get it right?

![Six validation faces with green plus signs for labelled landmarks and red crosses for Ridge predictions](assets/landmarks.png)

The green **+** marks show the labelled positions and the red **×** marks show my predictions. I picked examples from different points in the error distribution. The top row shows the lowest, median and highest errors. On the tilted face in the top right, you can see how far the predictions drift from the eyes and mouth.

## How I compared the models

I used 2,600 training images and 211 validation images. I started with a baseline that predicts the same average landmark positions for every face. Then I compared it with Ridge regression on pixel values and a CNN with three convolutional blocks.

I measured the Euclidean distance between the predicted and labelled points in the original 256 × 256 images, averaged over the five landmarks for each face. Lower values are better.

| Model | Mean error | Median error | 90th percentile |
|---|---:|---:|---:|
| Mean shape | 12.24 px | 11.08 px | 19.92 px |
| Ridge regression | **7.26 px** | **6.35 px** | 12.41 px |
| Small CNN | 8.11 px | 7.55 px | **12.33 px** |

Ridge reduced the mean error by **40.7%** compared with the baseline. The CNN had a slight edge at the 90th percentile. I chose Ridge for its lower mean and median errors and retrained it on the combined training and validation sets to generate [predictions for 554 test images](results_task2.csv).

## What I learned

I wanted to see which changes to a photo would make the model struggle. Adding Gaussian noise barely changed the mean error, but halving the brightness increased it from **7.26 to 8.61 pixels**. Looking at the predictions alongside those numbers helped me understand where the model was relying on lighting and how closely the face was aligned.

[Explore my notebook and saved outputs](face-alignment.ipynb) · [View the original report](report.pdf)

I worked from the university’s Colab worksheet. This public copy omits the dataset download links and download logs. The datasets are not included.
