"""OTA V11: bounded voxel evidence from calibrated metric depth; not solid reconstruction."""
import numpy as np


class Volume:
    def __init__(self, origin, shape, voxel_m=.05):
        self.origin = np.asarray(origin, dtype=float)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError('Invalid origin')
        if len(shape) != 3 or any(not isinstance(n, int) or n < 1 for n in shape) or np.prod(shape, dtype=object) > 1000000:
            raise ValueError('Invalid grid size (maximum 1 million voxels)')
        if not np.isfinite(voxel_m) or voxel_m <= 0:
            raise ValueError('Invalid voxel size')
        self.shape, self.voxel_m = tuple(shape), float(voxel_m)
        self.free = np.zeros(shape, np.uint32)
        self.surface = np.zeros(shape, np.uint32)
        self.frames = set()

    def add(self, depth, camera, world_from_camera, frame_id, *, tolerance_m=None):
        """Classify grid centers along observed rays; unseen/behind surface stays unknown."""
        if not isinstance(frame_id, str) or not frame_id or len(frame_id)>128 or frame_id in self.frames or len(self.frames)>=10000:
            raise ValueError('Invalid, duplicate or excessive frame ID')
        pose = np.asarray(world_from_camera, dtype=float)
        if pose.shape != (4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1]):
            raise ValueError('Invalid pose')
        rot = pose[:3,:3]
        if not np.allclose(rot.T@rot,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rot),1,atol=1e-6):
            raise ValueError('Invalid rotation')
        z = np.asarray(depth,dtype=float)
        if z.ndim != 2 or min(z.shape)<2:
            raise ValueError('Invalid depth')
        tol = self.voxel_m if tolerance_m is None else float(tolerance_m)
        if not np.isfinite(tol) or tol<=0:
            raise ValueError('Invalid tolerance')
        ids = np.arange(self.free.size)
        world = self.origin+(np.column_stack(np.unravel_index(ids,self.shape))+.5)*self.voxel_m
        xyz = (world-pose[:3,3])@rot
        positive = xyz[:,2]>1e-8
        ids, xyz = ids[positive], xyz[positive]
        u = camera.fx*xyz[:,0]/xyz[:,2]+camera.cx
        v = camera.fy*xyz[:,1]/xyz[:,2]+camera.cy
        h,w=z.shape
        inside = np.isfinite(u)&np.isfinite(v)&(u>=0)&(u<w-1)&(v>=0)&(v<h-1)
        ids,xyz,u,v=ids[inside],xyz[inside],u[inside],v[inside]
        x,y=np.floor(u).astype(int),np.floor(v).astype(int)
        neighbors=np.stack([z[y,x],z[y,x+1],z[y+1,x],z[y+1,x+1]],axis=1)
        good=np.isfinite(neighbors).all(axis=1)&(neighbors>0).all(axis=1)
        # Abstain at missing data and mixed foreground/background boundaries.
        ids,xyz,neighbors=ids[good],xyz[good],neighbors[good]
        lo,hi=neighbors.min(axis=1),neighbors.max(axis=1)
        smooth=(hi-lo)<=tol
        ids,xyz,lo,hi=ids[smooth],xyz[smooth],lo[smooth],hi[smooth]
        f=ids[xyz[:,2]<lo-tol]
        s=ids[(xyz[:,2]>=hi-tol)&(xyz[:,2]<=lo+tol)]
        self.free.ravel()[f]+=1; self.surface.ravel()[s]+=1
        self.frames.add(frame_id)
        return {'free_evidence':len(f),'surface_evidence':len(s)}

    def labels(self):
        """0 unknown, 1 free candidate, 2 surface candidate, 3 conflicting evidence."""
        return (self.free>0).astype(np.uint8)+2*(self.surface>0).astype(np.uint8)

    def export(self,path):
        np.savez_compressed(path,origin=self.origin,voxel_m=self.voxel_m,free=self.free,surface=self.surface,labels=self.labels())
