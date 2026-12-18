from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from planner_api import invoke,validate_proposal

PROPOSAL={'action':'read_files','files':['csrc/example.cpp'],'hypothesis':'fixture evidence needed',
    'evidence':[],'expected_effect':'fixture','risks':[],'edits':[]}

class PlannerAPI(unittest.TestCase):
    def setUp(self):
        outer=self;self.mode='ok';self.requests=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                outer.requests.append({'authorization':self.headers.get('Authorization'),
                    'body':json.loads(self.rfile.read(int(self.headers['Content-Length'])))})
                if outer.mode=='redirect':
                    self.send_response(302);self.send_header('Location','/must-not-follow');self.end_headers();return
                if outer.mode=='error':
                    self.send_response(500);self.end_headers();self.wfile.write(b'fixture-key-do-not-record');return
                response={'choices':[{'finish_reason':'length' if outer.mode=='truncated' else 'stop',
                    'message':{'content':json.dumps(PROPOSAL)}}],
                    'usage':{'total_tokens':12,'debug':'fixture-key-do-not-record'}}
                self.send_response(200);self.end_headers();self.wfile.write(json.dumps(response).encode())
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler);self.thread=Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.addCleanup(self.server.server_close);self.addCleanup(self.thread.join,2);self.addCleanup(self.server.shutdown)
        self.config={'base_url':f'http://127.0.0.1:{self.server.server_port}/v1','model':'protocol-fixture','api_key_env':'FIXTURE_KEY'}
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.directory=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'FIXTURE_KEY':'fixture-key-do-not-record','NO_PROXY':'127.0.0.1'});self.env.start();self.addCleanup(self.env.stop)
    def test_schema_request_and_secret_free_record(self):
        self.assertEqual(invoke(self.config,'fixture',{},self.directory,3),PROPOSAL)
        self.assertEqual(self.requests[0]['authorization'],'Bearer fixture-key-do-not-record')
        self.assertEqual(self.requests[0]['body']['response_format']['type'],'json_schema')
        for p in self.directory.iterdir():self.assertNotIn('fixture-key-do-not-record',p.read_text())
    def test_truncated_and_redirect_responses_never_become_patch(self):
        for mode in ['truncated','redirect']:
            self.mode=mode
            with self.assertRaises((ValueError,RuntimeError)):invoke(self.config,'fixture',{},self.directory,3)
            self.assertFalse((self.directory/'proposal.json').exists())
        self.assertEqual(len(self.requests),2)
    def test_http_error_does_not_record_body(self):
        self.mode='error'
        with self.assertRaisesRegex(RuntimeError,'HTTP 500') as ctx:invoke(self.config,'fixture',{},self.directory,3)
        self.assertNotIn('fixture-key',str(ctx.exception))
        for p in self.directory.iterdir():self.assertNotIn('fixture-key',p.read_text())
    def test_non_patch_cannot_smuggle_edits(self):
        p=dict(PROPOSAL,edits=[{'path':'csrc/a.cpp','old':'a','new':'b'}])
        with self.assertRaises(ValueError):validate_proposal(p)

if __name__=='__main__':unittest.main()
