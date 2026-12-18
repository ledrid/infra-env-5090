"""Linux same-machine controller transport; uses the same trusted worker protocol."""
import json
from pathlib import Path
import shutil
import subprocess


class Files:
    @staticmethod
    def copy(source,target):
        source,target=Path(source),Path(target)
        if source.resolve()!=target.resolve():
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    put=copy
    get=copy
    def listdir(self,path):return [p.name for p in Path(path).iterdir()]
    def rename(self,a,b):Path(a).rename(b)
    posix_rename=rename
    def open(self,path,mode='r'):
        return Path(path).open(mode+'b' if 'b' not in mode else mode)


class Process:
    def __init__(self,process):self.process=process
    def exit_status_ready(self):return self.process.poll() is not None
    def get_id(self):return self.process.pid


class Local:
    def __init__(self):self.sftp=Files();self.process=None
    def command(self,command):
        result=subprocess.run(['/bin/bash','-c',command],capture_output=True,text=True,timeout=120)
        if result.returncode:raise RuntimeError('Local worker command failed: '+result.stderr[-3000:])
        return result.stdout
    def start_worker(self,command,log):
        with Path(log).open('wb') as output:
            self.process=subprocess.Popen(['/bin/bash','-c',command],stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        return Process(self.process)
    def put_json(self,path,value):
        p=Path(path);temp=p.with_suffix(p.suffix+'.upload')
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(p)
    def read_json(self,path):return json.loads(Path(path).read_text(encoding='utf-8'))
    def exists(self,path):return Path(path).exists()
    def close(self):
        if self.process and self.process.poll() is None:
            try:self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
