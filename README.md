#  A CNN Learning Journey

I built this project to actually *understand* image classification, not just run a tutorial. So instead of jumping straight to a pretrained model, I built a CNN from scratch first, watched it overfit, fixed it, and then compared it against transfer learning — to see exactly why transfer learning works so well.

## The experiment

**Round 1 — CNN from scratch, no safety nets**
A basic 2-layer CNN, trained for 5 epochs on CIFAR-10.
- Train accuracy: 82.71%
- Test accuracy: 72.00%
- The ~11-point gap is a textbook overfitting signature — the model was memorizing training images rather than learning generalizable features.

**Round 2 — Same architecture, now with dropout + data augmentation**
Added random crops, horizontal flips, dropout (0.5), and batch normalization. Trained for 10 epochs.
- Train accuracy: 60.32% (lower — the model can no longer take shortcuts)
- Test accuracy: 70.03% (basically unchanged)
- The overfitting gap essentially disappeared. Accuracy on unseen data didn't improve much, but the model's *understanding* became far more honest.

**Round 3 — Transfer learning with ResNet18**
Same dataset, but starting from ImageNet-pretrained weights instead of random initialization. Only fine-tuned for 5 epochs.
- Train accuracy: 80.92%
- Test accuracy: 81.88%
- Higher accuracy *and* a near-zero train/test gap, in a fraction of the training time. The model didn't need to relearn what edges and textures look like — it already knew, and just adapted that knowledge to 10 new classes.

## What this taught me
Regularization (dropout, augmentation) fixes *overfitting*, but it doesn't automatically make a small model smarter — it just makes its self-assessment more honest. Real accuracy gains, in this case, came from starting with a model that already had strong visual priors. That's the actual case for transfer learning — not "it's easier," but "it starts from a much better place."

## Try it yourself
A live Gradio demo is included — upload any image and see how the model classifies it across 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

Fair warning: the model was trained on tiny 32x32 images, so it sometimes gets tripped up by close-up, high-resolution photos where fine detail matters (my test deer photo got classified as a cat — funny but explainable: at 32x32, a deer fawn's face genuinely loses the features that make it obviously not a cat).

## Tech stack
PyTorch, torchvision, Gradio, Google Colab (T4 GPU)

## Repo contents
- `cifar10_classifier.ipynb` — full notebook, all 3 rounds of experiments
- `requirements.txt` — dependencies to reproduce this
