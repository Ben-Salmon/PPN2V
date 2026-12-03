############################################
#   Prediction
############################################

import numpy as np
import torch



def predict(im, net, noiseModel, device, outScaling, bounds=None, sampleChunk=100):
    '''
    Process an image using our network.
    
    Parameters
    ----------
    im: numpy array
        2D image we want to process, or a batch of them with shape [B, H, W]
    net: a pytorch model
        the network we want to use
    noiseModel: NoiseModel
        The noise model to be used.
    device:
        The device your network lives on, e.g. your GPU
    outScaling: float
        We found that scaling the output by a factor (default=10) helps to speedup training.
    bounds (optional): tuple
        The (min, max) intensity bounds of the image, for noise models that need them.
    sampleChunk: int
        Number of samples whose likelihoods are evaluated at once, to limit memory. The result doesn't depend on it.
    Returns
    ----------
    means: numpy array
        Image containing the means of the predicted prior distribution, with the shape of im.
        This is similar to normal N2V.
    mseEst: numpy array
        Image containing the MMSE prediction, computed using the prior and noise model.
    '''
    stdTorch=torch.Tensor(np.array(net.std)).to(device)
    meanTorch=torch.Tensor(np.array(net.mean)).to(device)
    
    #im=(im-net.mean)/net.std
    
    inputs_raw = torch.as_tensor(np.asarray(im, dtype=np.float32).reshape(-1, 1, *im.shape[-2:]), device=device)
    
    # normalize
    inputs = (inputs_raw-meanTorch)/stdTorch


    with torch.no_grad():
        output=net(inputs)

    samples = (output).permute(1, 0, 2, 3)*outScaling #We found that this factor can speed up training
    
    # denormalize
    samples = samples * stdTorch + meanTorch
    means = torch.mean(samples,dim=0,keepdim=True)[0,...] # Sum up over all samples
    means=means.cpu().detach().numpy()
    means=means.reshape(im.shape)
    
    if noiseModel is not None:
        
        # call likelihood using denormalized observations and samples
        minBound, maxBound = (None, None) if bounds is None else bounds
        with torch.no_grad():
            # Observations as [1, B, H, W], against samples of shape [samples, B, H, W]. Evaluated a chunk of
            # samples at a time, as the noise model's intermediates are K times the size of the samples
            observations = inputs_raw.permute(1, 0, 2, 3)
            logLikelihoods=torch.cat([noiseModel.log_likelihood(observations, chunk, minBound, maxBound)
                                      for chunk in samples.split(sampleChunk)])

        # Posterior weights of the samples, normalised in log space so they can't underflow
        weights = torch.softmax(logLikelihoods, dim=0)
        mseEst = torch.sum(weights*samples,dim=0,keepdim=True)[0,...] # Sum up over all samples

        # Get data from GPU
        mseEst=mseEst.cpu().detach().numpy()
        mseEst=mseEst.reshape(im.shape)
        return means,mseEst
    
    else:
        return means, None


def tiledPredict(im, net, ps, overlap, noiseModel, device, pad=False, outScaling=10.0, bounds=None, batchSize=1):
    '''
    Tile the image to save GPU memory.
    Process it using our network.
    
    Parameters
    ----------
    im: numpy array
        2D image we want to process
    net: a pytorch model
        the network we want to use
    ps: int
        the widht/height of the square tiles we want to use in pixels
    overlap: int
        number of pixels we want the tiles to overlab in x and y
    noiseModel: NoiseModel
        The noise model to be used. If None, function will not return MMSE estimate
    device:
        The device your network lives on, e.g. your GPU
    outScaling: float
        We found that scaling the output by a factor (default=10) helps to speedup training.
    bounds (optional): tuple
        The (min, max) intensity bounds of the image, for noise models that need them.
    pad: bool
        (default=False)
        If True : We use padding for the last patch in each row/column.
        If False: (default) The last patch in each row/column is aligned to the right/bottom border of the image.
                  This might have the potential to cause discontinuities.
    batchSize: int
        Number of tiles processed at once. Only without padding.
    
    Returns
    ----------
    means: numpy array
        Image containing the means of the predicted prior distribution.
        This is similar to normal N2V.
    mseEst: numpy array
        Image containing the MMSE prediction, computed using the prior and noise model.
        Will be only returned if a noise model is provided
    '''
    if pad:
        assert batchSize == 1, "Tiles are only batched without padding"
        return tiledPredict_pad(im, net, ps, overlap, noiseModel, device, outScaling, bounds)
    else:
        return tiledPredict_reflect(im, net, ps, overlap, noiseModel, device, outScaling, bounds, batchSize)    
    

def tiledPredict_pad(im, net, ps, overlap, noiseModel, device, outScaling=10.0, bounds=None):
    '''
    Tile the image to save GPU memory.
    Process it using our network.
    We use padding for the last patch in each row/column.

    
    Parameters
    ----------
    im: numpy array
        2D image we want to process
    net: a pytorch model
        the network we want to use
    ps: int
        the widht/height of the square tiles we want to use in pixels
    overlap: int
        number of pixels we want the tiles to overlab in x and y
    noiseModel: NoiseModel
        The noise model to be used. If None, function will not return MMSE estimate
    device:
        The device your network lives on, e.g. your GPU
    outScaling: float
        We found that scaling the output by a factor (default=10) helps to speedup training.
    bounds (optional): tuple
        The (min, max) intensity bounds of the image, for noise models that need them.
        
    Returns
    ----------
    means: numpy array
        Image containing the means of the predicted prior distribution.
        This is similar to normal N2V.
    mseEst: numpy array
        Image containing the MMSE prediction, computed using the prior and noise model.
        Will be only returned if a noise model is provided
    '''
    
    means=np.zeros(im.shape)
    if noiseModel is not None:
        mseEst=np.zeros(im.shape)
    xmin=0
    ymin=0
    xmax=ps
    ymax=ps
    ovLeft=0
    while (xmin<im.shape[1]):
        ovTop=0
        while (ymin<im.shape[0]):

            inputPatch=im[ymin:ymax,xmin:xmax]
            padX=ps-inputPatch.shape[1]
            padY=ps-inputPatch.shape[0]
             
            inputPatch=np.pad(inputPatch,((0, padY),(0,padX)), 'constant', constant_values=(net.mean,net.mean) )
            #inputPatch=np.pad(inputPatch,((0, padY),(0,padX)), 'reflect')     
            a,b = predict(inputPatch, net, noiseModel, device, outScaling=outScaling, bounds=bounds)       
            a=a[:a.shape[0]-padY, :a.shape[1]-padX] 

            means[ymin:ymax,xmin:xmax][ovTop:,ovLeft:] = a[ovTop:,ovLeft:]
            if noiseModel is not None:
                b=b[:b.shape[0]-padY, :b.shape[1]-padX] 

                mseEst[ymin:ymax,xmin:xmax][ovTop:,ovLeft:] = b[ovTop:,ovLeft:]
            ymin=ymin-overlap+ps
            ymax=ymin+ps
            ovTop=overlap//2
        ymin=0
        ymax=ps
        xmin=xmin-overlap+ps
        xmax=xmin+ps
        ovLeft=overlap//2
        
    if noiseModel is not None:   
        return means, mseEst
    else:
        return means
    
def tiledPredict_reflect(im, net, ps, overlap, noiseModel, device, outScaling=10.0, bounds=None, batchSize=1):
    '''
    Tile the image to save GPU memory.
    Process it using our network.
    The last patch in each row/column is aligned to the right/bottom border of the image.
    This might have the potential to cause discontinuities.
    
    Parameters
    ----------
    im: numpy array
        2D image we want to process
    net: a pytorch model
        the network we want to use
    ps: int
        the widht/height of the square tiles we want to use in pixels
    overlap: int
        number of pixels we want the tiles to overlab in x and y
    noiseModel: NoiseModel
        The noise model to be used. If None, function will not return MMSE estimate
    device:
        The device your network lives on, e.g. your GPU
    outScaling: float
        We found that scaling the output by a factor (default=10) helps to speedup training.
    bounds (optional): tuple
        The (min, max) intensity bounds of the image, for noise models that need them.
    batchSize: int
        Number of tiles processed at once. Tiles are all ps x ps, so the result doesn't depend on it.
        
    Returns
    ----------
    means: numpy array
        Image containing the means of the predicted prior distribution.
        This is similar to normal N2V.
    mseEst: numpy array
        Image containing the MMSE prediction, computed using the prior and noise model.
        Will be only returned if a noise model is provided
    '''
    
    means=np.zeros(im.shape)
    if noiseModel is not None:
        mseEst=np.zeros(im.shape)
    # Each tile's region of the image, the top left corner of the ps x ps patch it's predicted
    # from, and the overlap it leaves to the previous tiles
    tiles=[]
    xmin=0
    ymin=0
    xmax=ps
    ymax=ps
    ovLeft=0
    while (xmin<im.shape[1]):
        ovTop=0
        while (ymin<im.shape[0]):
            ymin_ = min(im.shape[0], ymax)-ps
            xmin_ = min(im.shape[1], xmax)-ps
            tiles.append((ymin, ymax, xmin, xmax, ymin_, xmin_, ovTop, ovLeft))
            ymin=ymin-overlap+ps
            ymax=ymin+ps
            ovTop=overlap//2
        ymin=0
        ymax=ps
        xmin=xmin-overlap+ps
        xmax=xmin+ps
        ovLeft=overlap//2

    for i in range(0, len(tiles), batchSize):
        batch = tiles[i:i+batchSize]
        patches = np.stack([im[t[4]:t[4]+ps, t[5]:t[5]+ps] for t in batch])
        a,b = predict(patches, net, noiseModel, device, outScaling=outScaling, bounds=bounds)
        for j, (ymin, ymax, xmin, xmax, ymin_, xmin_, ovTop, ovLeft) in enumerate(batch):
            lastPatchShiftY = ymin-ymin_
            lastPatchShiftX = xmin-xmin_
            means[ymin:ymax,xmin:xmax][ovTop:,ovLeft:] = a[j][lastPatchShiftY:,lastPatchShiftX:][ovTop:,ovLeft:]
            if noiseModel is not None:
                mseEst[ymin:ymax,xmin:xmax][ovTop:,ovLeft:] = b[j][lastPatchShiftY:,lastPatchShiftX:][ovTop:,ovLeft:]
        
    if noiseModel is not None:   
        return means, mseEst
    else:
        return means

