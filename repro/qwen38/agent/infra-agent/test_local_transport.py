import os
from pathlib import Path
import shlex
import sys
import tempfile
import time
import unittest
from local_transport import Local

@unittest.skipUnless(os.name=='posix','Linux controller transport integration')
class LocalTransport(unittest.TestCase):
    def test_actual_worker_process_and_atomic_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);transport=Local()
            program='import json;from pathlib import Path;Path('+repr(str(root/'state.json'))+').write_text(json.dumps({"state":"COMPLETE"}))'
            channel=transport.start_worker('exec '+shlex.quote(sys.executable)+' -c '+shlex.quote(program),root/'log')
            deadline=time.monotonic()+5
            while not channel.exit_status_ready() and time.monotonic()<deadline:time.sleep(.02)
            self.assertTrue(channel.exit_status_ready());self.assertEqual(transport.read_json(root/'state.json')['state'],'COMPLETE')
            transport.put_json(root/'proposal.json',{'action':'stop'});self.assertEqual(transport.read_json(root/'proposal.json'),{'action':'stop'})
            transport.close()
    def test_close_stops_unfinished_process(self):
        with tempfile.TemporaryDirectory() as d:
            transport=Local();channel=transport.start_worker('exec '+shlex.quote(sys.executable)+" -c 'import time;time.sleep(60)'",Path(d)/'log')
            transport.close();self.assertTrue(channel.exit_status_ready())

if __name__=='__main__':unittest.main()
