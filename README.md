<h2>TensorFlow-FlexUNet-Image-Segmentation-Car-Parts (2025/12/24)</h2>
Toshiyuki Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for Car-Parts 
based on our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a> 
(TensorFlow Flexible UNet Image Segmentation Model for Multiclass) , 
and a DownScaled <a href="https://drive.google.com/file/d/13G1mKBpodLmH29r0kWzsHEApMbF4UkML/view?usp=sharing">
Augmented-Car-Parts-ImageMask-Dataset.zip</a> which was derived by us from
<br><br>
<a href="https://www.kaggle.com/datasets/intelecai/car-segmentation/data"><b>Car Segmentation</b></a>
<br>
Semantics segmentation of car parts like windows, wheels, etc
<br><br>
<hr>
<b>Actual Image Segmentation for the original Car-Parts Images </b><br>
As shown below, the inferred masks look similar to the ground truth masks. <br><br>
<a href="#color-class-mapping-table">Color class mapping table</a>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10001.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10001.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10001.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10024.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10024.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10024.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10030.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10030.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10030.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1  Dataset Citation</h3>
The dataset used here was derived from 
<br><br> 
<a href="https://www.kaggle.com/datasets/intelecai/car-segmentation/data"><b>Car Segmentation</b></a>
<br>
Semantics segmentation of car parts like windows, wheels, etc
<br><br>
<!--
<a href="https://www.intelec.ai/"> Intelec AI</a>
<br><br>
-->
<b>About Dataset</b><br>
<b>Content</b><br>
This is a sample semantic image segmentation dataset. It contains images of cars and their segmentation masks. <br>
Most of the images were taken from side of the car. Image and its corresponding mask have the same name. <br>
For example, 003.png in the "masks" folder corresponds to the 003.png file in the "images" folder. Each pixel in a mask shows 
the class of the corresponding pixel in the corresponding image. For example, if value of pixel (3, 7) is 1, it means pixel (3,7) 
in the corresponding image belongs to class 1. We have following 5 classes in this dataset:
<ul>
<li>0 - background</li>
<li>1 - car</li>
<li>2 - wheel</li>
<li>3 - light</li>
<li>4 - windows</li>
</ul>
Half of the images were collected from the Internet (especially from 
<a href="https://unsplash.com/">unsplash.com</a>) and another half were taken in the streets.
<br><br>
<!--
<b>Acknowledgements</b><br>
Thanks to <a href="https://unsplash.com/">unsplash.com</a> for making a lot of high quality images available free of charge. 
Thanks to David Salathé for spending his time to take the rest of the photos and also annotating the whole dataset.
<br>
If you're inspired like us to build image classification, object detection and image segmentation models,
 visit our blog <a href="https://blog.intelec.ai/"> blog.intelec.ai </a>for a lot of case studies and demos :)
 <br><br>
 -->
 <b>License</b><br>
You can use this dataset freely in your private or commercial projects. 
<br>
<br>
<h3>
2 Car-Parts ImageMask Dataset
</h3>
 If you would like to train this Car-Parts Segmentation model by yourself,
 please download 
 <a href="https://drive.google.com/file/d/13G1mKBpodLmH29r0kWzsHEApMbF4UkML/view?usp=sharing">
Augmented-Car-Parts-ImageMask-Dataset.zip</a> 
, expand the downloaded, ant put it under dataset folder to be.<br>
<pre>
./dataset
└─Car-Parts
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>Car-Parts Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Car-Parts/Car-Parts_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is not so large to use for a training set of our segmentation model.
<br>
We used the following color-class mapping table to generate our colorized masks, and define a rgb_map mask format between indexed 
colors and rgb colors in <a href="./projects/TensorFlowFlexUNet/Car-Parts/train_eval_infer.config">train_eval_infer.config</a>.<br>
<br>
<a id="color-class-mapping-table"><b>Car-Parts color class mapping table</b></a>
<table border=1 style='border-collapse:collapse;' cellpadding='5'>
<tr><th>Indexed Color</th><th>Color</th><th>RGB</th><th>Class</th></tr>
<tr><td>1</td><td with='80' height='auto'><img src='./color_class_mapping/Car.png' widith='40' height='25'></td><td>(150, 150, 150)</td><td>Car</td></tr>
<tr><td>2</td><td with='80' height='auto'><img src='./color_class_mapping/Wheel.png' widith='40' height='25'></td><td>(0, 0, 255)</td><td>Wheel</td></tr>
<tr><td>3</td><td with='80' height='auto'><img src='./color_class_mapping/Lights.png' widith='40' height='25'></td><td>(255, 255, 0)</td><td>Lights</td></tr>
<tr><td>4</td><td with='80' height='auto'><img src='./color_class_mapping/Window.png' widith='40' height='25'></td><td>(0, 255, 255)</td><td>Windows</td></tr>
</table>

<br>
<b>Train_images_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_masks_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/train_masks_sample.png" width="1024" height="auto">
<br>

<h3>
3 Train TensorflowFlexUNet Model
</h3>
 We trained Car-Parts TensorflowFlexUNet Model by using the 
<a href="./projects/TensorFlowFlexUNet/Car-Parts/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Car-Parts and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters=16</b> and a large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorflowUNet.py">TensorflowUNet.py</a> 
and a large num_layers (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False

num_classes    = 5

base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8

dropout_rate   = 0.04
dilation       = (1,1)
</pre>

<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>

<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and "dice_coef_multiclass".<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b >Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.5
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b></b><br>
<b>RGB color map</b><br>
rgb color map dict for Car-Parts 1+4 classes.<br>
<pre>
[mask]
mask_file_format = ".png"
;Car-Parts 1+4
rgb_map = {(0,0,0):0,(150,150,150):1, (0,0,255):2, (255,255,0):3, (0,255,255):4}
</pre>
<b>Epoch change inference callbacks</b><br>
Enabled epoch_change_infer callback.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
epoch_changeinfer        = False
epoch_changeinfer_dir    = "./epoch_changeinfer"
num_infer_images         = 6
</pre>
By using this epoch_change_infer callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> <br> 
<b>Epoch_change_inference output at starting (1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (33,34,35)</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/epoch_change_infer_at_middlepoint.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (68,69,70)</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>

<br>
In this experiment, the training process was stopped at epoch 70 by EarlyStoppingCallback.<br><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/train_console_output_at_epoch70.png" width="880" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Car-Parts/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Car-Parts/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/eval/train_losses.png" width="520" height="auto"><br>
<br>

<h3>
4 Evaluation
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Car-Parts</b> folder,<br>
and run the following bat file to evaluate TensorflowFlexUNet model for Car-Parts.<br>
<pre>
>./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py  ./train_eval_infer.config
</pre>
Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/evaluate_console_output_at_epoch70.png" width="880" height="auto">
<br><br>Image-Segmentation-Car-Parts

<a href="./projects/TensorFlowFlexUNet/Car-Parts/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this Car-Parts/test was not low, and dice_coef_multiclass  not so high as shown below.
<br>
<pre>
categorical_crossentropy,0.0714
dice_coef_multiclass,0.966
</pre>
<br>
<h3>5 Inference</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Car-Parts</b> folder<br>
,and run the following bat file to infer segmentation regions for images by the Trained-TensorflowFlexUNet model for Car-Parts.<br>
<pre>
>./3.infer.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Car-Parts/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for the original Car-Parts Images</b><br>
As shown below, the inferred masks predicted by our segmentation model trained on the dataset appear similar to the ground truth masks.
<br>
<a href="#color-class-mapping-table">Color class mapping table</a>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10002.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10002.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10002.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10005.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10005.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10005.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10010.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10010.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10010.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10014.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10014.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10014.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10022.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10022.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10022.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/images/10033.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test/masks/10033.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Car-Parts/mini_test_output/10033.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br>
<br>
<b>2.  Car Parts Dataset</b><br>
Data Science & Machine Learning Research Laboratory (DSMLR)<br>
<a href="https://github.com/dsmlr/Car-Parts-Segmentation">
https://github.com/dsmlr/Car-Parts-Segmentation
</a>


