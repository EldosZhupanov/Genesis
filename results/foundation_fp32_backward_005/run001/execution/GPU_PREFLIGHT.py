import ctypes,json,time,uuid
from pathlib import Path
began=time.monotonic()
lib=ctypes.CDLL('/usr/lib/wsl/lib/libcuda.so.1')
log={'scope':'PRELAUNCH_NATIVE_DRIVER_QUERY_ONLY_NO_CONTEXT_OR_KERNEL','calls':[],'library':'/usr/lib/wsl/lib/libcuda.so.1'}
def call(name,types,*args):
 f=getattr(lib,name);f.argtypes=types;f.restype=ctypes.c_int
 status=f(*args);log['calls'].append(dict(name=name,status=status))
 if status:raise RuntimeError(name+' status '+str(status))
call('cuInit',[ctypes.c_uint],0)
count=ctypes.c_int();call('cuDeviceGetCount',[ctypes.POINTER(ctypes.c_int)],ctypes.byref(count))
assert count.value>0,'No CUDA devices'
dev=ctypes.c_int();call('cuDeviceGet',[ctypes.POINTER(ctypes.c_int),ctypes.c_int],ctypes.byref(dev),0)
name=ctypes.create_string_buffer(256);call('cuDeviceGetName',[ctypes.c_void_p,ctypes.c_int,ctypes.c_int],name,256,dev)
major,minor=ctypes.c_int(),ctypes.c_int();call('cuDeviceComputeCapability',[ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_int),ctypes.c_int],ctypes.byref(major),ctypes.byref(minor),dev)
class UUID(ctypes.Structure):_fields_=[('bytes',ctypes.c_ubyte*16)]
u=UUID();call('cuDeviceGetUuid_v2',[ctypes.POINTER(UUID),ctypes.c_int],ctypes.byref(u),dev)
ver=ctypes.c_int();call('cuDriverGetVersion',[ctypes.POINTER(ctypes.c_int)],ctypes.byref(ver))
log.update(name=name.value.decode(),capability=[major.value,minor.value],uuid=str(uuid.UUID(bytes=bytes(u.bytes))),driver_api=ver.value,device_count=count.value,elapsed_s=time.monotonic()-began)
assert '4050' in log['name'] and log['capability']==[8,9],log
assert log['uuid']=='462b4d1e-8acd-8721-7759-470ae5e4bc33',log
log['status']='NATIVE_DEVICE_PREFLIGHT_PASS'
Path(__file__).with_suffix('.json').write_text(json.dumps(log,indent=2)+'\n')
print(json.dumps(log,indent=2))
