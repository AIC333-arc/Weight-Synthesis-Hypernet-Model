# Weight-Synthesis-Hypernet-Model

This Github repository contains the code for one of my more recent inventions - ChronoFormer. Chronoformer works by training 10 sub transformer models on slices of time series data, projecting their weights using a convolutionla neural network as weight images, and then updating the weights of a larger global transformer model with those projected weights. I still need to do more testing (specifically on benchmark datasets like ETTH1), but this is the core model.
