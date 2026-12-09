# RetinaMNIST: Explainable Diabetic Retinopathy Severity Classification

## Reproducibility

The project was created in Google Colab using Python and PyTorch. To reproduce experiments, install required libraries:

```bash
pip install torch numpy pandas matplotlib seaborn scikit-learn pillow pyyaml tqdm
```

Open `main.ipynb` in the Google Colab, mount Google Drive and make sure the dataset is available at `data/raw/retinamnist.npz`.

Execute cells in the notebook one after another. The notebook runs with random seed 42, trains and evaluates both models and saves model weights, metrics and visualisations.

CUDA is executed if available, otherwise, CPU. Trained models are saved in `saved_models/` and experimental outputs in `results/`.

## 1. Introduction

Diabetic retinopathy is a diabetes-related eye disease that may damage the retina. This is a crucial task within image analysis: severity classification based on retinal images. The task for this project is to use the RetinaMNIST dataset from the MedMNIST collection to train a CNN to classify retinal images into five categories of severity, represented by labels 0 through 4, which are ordered in increasing severity.

The primary research question is whether ordinal learning can lead to better severity classification than conventional multi-class classification.

Two models are executed and compared:

- **BaselineCNN:** A conventional CNN trained with weighted cross-entropy loss.
- **Proposed OrdinalCNN:** A CNN using a latent severity score and 4 ordered thresholds, trained using weighted binary cross-entropy.

BaselineCNN serves as an appropriate reference because it classifies a dataset of the same size using a multi-class classification approach and features an architecture similar to that employed for feature extraction. OrdinalCNN uses the same general feature extractor but it introduces changes in the representation of the output and learning target based on the ordering of the labels.

The first hypothesis was that ordinal learning will enhance class-balanced performance and agreement between predicted and actual severity levels. The use of Grad-CAM to visualise image regions that affect the model's predictions. This project is for academic research, not clinical diagnosis.

## 2. Dataset

The project uses the RetinaMNIST dataset stored locally as `data/raw/retinamnist.npz`. The predefined dataset splits are used without creating new random train, validation or test partitions.

| Dataset split | Number of images | Image dimensions |
|---|---:|---|
| Training | 1,080 | 28 × 28 × 3 |
| Validation | 120 | 28 × 28 × 3 |
| Testing | 400 | 28 × 28 × 3 |
| **Total** | **1,600** | **28 × 28 × 3** |

The images contain the three colour channels and are initially represented as `uint8` arrays with pixel values between 0 and 255. The labels represent five severity classes, from Class 0 to Class 4.

The dataset is imbalanced:

| Class | Training | Validation | Testing |
|---|---:|---:|---:|
| Class 0 | 486 | 54 | 174 |
| Class 1 | 128 | 12 | 46 |
| Class 2 | 206 | 28 | 92 |
| Class 3 | 194 | 20 | 68 |
| Class 4 | 66 | 6 | 20 |

There are the most examples in Class 0 and the fewest examples in Class 4. This imbalance makes accuracy alone inadequate for evaluating the performance of the model. The notebook also produces image samples, class-distribution plots and the pixel-intensity visualisations, saved in `results/graphs/`.

## 3. Methodology

### 3.1 Preprocessing and data loading

The notebook loads the predefined training, validation and test arrays from the dataset file. Label arrays are reshaped from `(N, 1)` to `(N,)`. Images are converted from NHWC format to PyTorch's NCHW format, converted to `float32` and normalised by dividing pixel values by 255. Labels are converted to `long` tensors.

A custom PyTorch `Dataset` class and `DataLoader` objects are used. The batch size is 32. Training data are shuffled, while validation and test data are not shuffled. No additional image augmentation is applied.

### 3.2 Handling class imbalance

Weighted loss functions are used for class imbalance. BaselineCNN adopts the balanced class weight method for calculating class weights from the training labels. These weights are supplied to `CrossEntropyLoss`, giving greater importance to less frequent classes.

OrdinalCNN converts each label into four cumulative binary targets. Target level shows that the severity label is higher than one of the four thresholds: 0, 1, 2 or 3. Weights are computed from the training data and applied when using `BCEWithLogitsLoss`. In both of them, the weights are determined by training labels and not training test labels.

### 3.3 BaselineCNN architecture

BaselineCNN is a conventional five-class CNN. It has three convolutional blocks with 32, 64, and 128 output channels in its feature extractor. Each convolution uses a 3 × 3 kernel and is followed by batch normalisation and ReLU activation. The first 2 blocks are followed by max pooling.

Adaptive average pooling reduces the extracted feature maps to a 1 × 1 representation. The classifier consists of flattening, dropout, a fully connected layer of 64 units, ReLU activation, additional dropout and finally a layer with 5 output units. The model is trained with weighted cross-entropy loss and the class is determined by the highest output logit.

### 3.4 Proposed OrdinalCNN architecture

OrdinalCNN uses the same convolutional feature extractor as BaselineCNN. This comparison is more controlled, since the main difference between them is the formulation of the classification, as opposed to the structure of the feature extraction.

The extracted features are mapped to 64 units by a shared fully connected layer after adaptive average pooling. Before a single linear output yields a latent severity score, ReLU activation and dropout is used. The score is matched to four severity thresholds to produce a cumulative severity prediction.

The thresholds are parameterized by a base value and cumulative softplus-transformed differences, which keep them ordered. The model is trained with weighted binary cross-entropy with logits. In prediction, the sigmoid outputs are compared with 0.5 and the class with the most positive threshold prediction is chosen.

This is a different perspective on the ordered relationship of severity categories, as different to a typical multi-class classification technique that views each class as independent.

### 3.5 Training procedure

Both models use the Adam optimiser with weight decay of 0.0001. Training is limited to a maximum of 50 epochs, with early stopping patience of 10 epochs. A `ReduceLROnPlateau` scheduler monitors validation accuracy and reduces the learning rate by a factor of 0.5, using a patience of four epochs.

The random seed is 42 for Python, NumPy and PyTorch. Where available, deterministic CUDA settings are enabled. The validation set is used for model selection and for tuning the learning parameters; the test set is used for final evaluation.

## 4. Experimental Setup

### 4.1 Computing environment

Google Colab (GPU) was used to develop and run the project. The execution environment that was recorded was:

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| Python | 3.13.18 |
| Deep learning framework | PyTorch 2.14.1+cu130 |
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.6.1 |
| Matplotlib | 3.10.0 |
| Seaborn | 0.13.2 |
| Pillow | 13.0.0 |
| PyYAML | 6.0.4 |
| GPU | NVIDIA Tesla T4 |
| Reported GPU memory | 14.56 GB |
| CUDA | Available |
| Selected device | CUDA (`cuda`) |
| Random seed | 42 |


### 4.2 Hyperparameter selection

Each model was separately searched for a learning rate. The candidate values were 0.01, 0.001 and 0.0001. The maximum number of epochs per experiment was 50, with early stopping, and the best validation accuracy was recorded.

| Model | Learning rate | Best validation accuracy |
|---|---:|---:|
| BaselineCNN | 0.01 | 0.5417 |
| BaselineCNN | 0.001 | 0.5333 |
| BaselineCNN | 0.0001 | 0.5417 |
| OrdinalCNN | 0.01 | 0.4833 |
| OrdinalCNN | 0.001 | 0.5333 |
| OrdinalCNN | 0.0001 | 0.4833 |

BaselineCNN achieved the highest validation accuracy of 0.5417 with both 0.01 and 0.0001. The notebook selects the first maximum from the candidate list, yielding a learning rate of 0.01. Finally, ordinalCNN achieved the best validation accuracy of 0.5333 at a learning rate of 0.001. The selected values were used to reinitialize and retrain the final models.

### 4.3 Evaluation metrics

The models are evaluated by accuracy, macro precision, macro recall, macro F1 score, mean absolute error (MAE) and quadratic weighted kappa (QWK). Accuracy covers the entire ensemble of correct predictions while macro-averaged metrics assign each class equally. MAE measures numerical distance between predicted and the actual severity labels. QWK measures agreement while accounting for ordered distance between classes.

## 5. Results and Discussion

### 5.1 Final test results

Final evaluation was performed on held-out test set of 400 images.

| Metric | BaselineCNN | Proposed OrdinalCNN |
|---|---:|---:|
| Accuracy | **0.4875** | 0.4850 |
| Macro precision | 0.2510 | **0.3872** |
| Macro recall | 0.3054 | **0.4148** |
| Macro F1-score | 0.2567 | **0.3870** |
| MAE | **0.7325** | 0.7975 |
| Quadratic weighted kappa | 0.5319 | **0.5882** |

OrdinalCNN achieved higher macro precision, macro recall, macro F1-score and QWK. These results indicate that it provides more balanced class-level performance and stronger ordinal agreement than the baseline in this experiment. However, BaselineCNN achieved slightly higher accuracy and lower MAE. Therefore, the proposed model did not perform better across every metric.

### 5.2 Class-level performance

The baseline performed particularly well on Class 0, with an F1-score of 0.76 and achieved an F1-score of 0.44 for Class 2. However it did not correctly predict any test examples as Class 3 or Class 4. This indicates that the model has difficulty identifying the more severe cases.

The OrdinalCNN predicted examples from all 5 classes. Its class-level F1-scores for the Classes 0 to 4 were 0.75, 0.27, 0.33, 0.33 and 0.25, respectively. This indicates the more balanced result than the baseline, even though performance remaains limited. The Class 4 results should be understood carefully as only 20 test images belong to this class.

The confusion matrices and detailed classification reports are available in `results/graphs/` and `results/model_results/`.

### 5.3 Training behaviour and explainability

BaselineCNN took around 4.57 seconds, and OrdinalCNN took around 7.53 seconds for the final BaselineCNN training run. BaselineCNN stopped after 12 epochs and OrdinalCNN after 31 epochs through early stopping.

Training and validation loss curves are provided for both models. Their loss values should not be directly compared because the baseline uses weighted cross-entropy and the proposed model uses weighted binary cross-entropy over four thresholds.

Grad-CAM visualisations are displayed that show the regions of the image that affect the OrdinalCNN prediction. Their resolution is low, however, and they fail to confirm clinically meaningful explanations.

In summary, OrdinalCNN enhanced macro-averaged metrics and QWK, but not accuracy or MAE. The early hypothesis is therefore partially confirmed.

## 6. Limitations and Responsible AI

The small number of images is a limitation of this experiment, as well as the class imbalance and low resolution of the images. Only three learning rates and two CNN architectures were tested. The generalisation of the models to the other datasets and clinical situations is not guaranteed, as they were trained and tested on basis of predefined dataset splits. Grad-CAM visualisations are also not confirmed to provide clinically meaningful explanations.
These models are for academic research purposes only and should not be used for the medical diagnosis or treatment decisions. For future clinical use, external validation, expert assessment and suitable ethical approval would be necessary.

## 7. Conclusion and Future Work

This project involves the implementation and evaluation of a CNN and an ordinal-learning CNN for five classes of severity classification of RetinaMNIST. The proposed OrdinalCNN outperforms the baseline in terms of macro precision, macro recall, macro F1-Score, and quadratic weighted kappa. The baseline achieved marginally higher accuracy and lower MAE, however.

The results suggest that explicit modeling of the ordered relationship between the severity labels is a worthwhile method to explore, especially if class-balanced performance and ordinal agreement are of interest. However both models exhibit significant classification errors and do not provide clinical reliability.

Future work may involve higher resolution images, more training data, judicious image augmentation, wider hyperparameter sweeps, other ordinal-learning techniques, and repeated-seed tests and external validation. Additional validation of Grad-CAM explanations by domain experts would also be beneficial.

## 8. AI Transparency Declaration

**AITS Level: 1 – No AI**

This assessment was not researched, developed, programmed, experimented, analyzed, interpreted or documented using any artificial intelligence (AI) tools. All work was completed independently.

