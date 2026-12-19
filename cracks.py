"""DeepCrack inference for the Paul et al. synthetic fine-tune, DOI 10.5281/zenodo.22968130."""
import argparse
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from neural import tiled, read, save


def infer(source,weights,out):
    if hashlib.md5(weights.read_bytes()).hexdigest()!='2d96ca3f15557e1358ae7dbc809029a5':
        raise ValueError('Unexpected DeepCrack checkpoint')
    state = torch.load(weights,map_location='cpu',weights_only=True)['model']
    torch.set_num_threads(6)

    def conv(x,key):
        return F.conv2d(x,state[key+'.weight'],state[key+'.bias'],padding=1)

    def block(x,key):
        for j in range(2 if int(key[-1])<=2 else 3):
            x = conv(x,f'{key}.nn.{j}.conv').relu()
        return x

    @torch.inference_mode()
    def predict(tile):
        x = torch.from_numpy(tile[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
        x = (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        skips, maps = [], []
        for i in range(1,6):
            a = block(x,f'down{i}')
            x,idx = F.max_pool2d(a,2,return_indices=True)
            skips.append((a,idx))
        for i in range(5,0,-1):
            a,idx = skips.pop()
            x = block(F.max_unpool2d(x,idx,2),f'up{i}')
            y = F.interpolate(torch.cat((a,x),1),scale_factor=2**(i-1),
                              mode='bilinear',align_corners=False)
            y = conv(y,f'fuse{i}.nn.conv').relu()
            maps.append(conv(y,f'fuse{i}.conv'))
        return (conv(torch.cat(maps,1),'final').sigmoid()*255)[0,0].numpy()

    result = tiled(read(source,1),predict,256,256,24)
    print('Maximum response',result.max(),'pixels >= 0.5',int((result>=128).sum()))
    save(out,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','weights','out'):
        p.add_argument(key,type=Path)
    infer(**vars(p.parse_args()))
