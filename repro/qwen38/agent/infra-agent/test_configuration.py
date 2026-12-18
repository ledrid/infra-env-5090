import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from runtime_config import apply_profile,load_profile,workspace_env
from local_transport import Files,Local

class Configuration(unittest.TestCase):
    def test_cli_overrides_profile_and_default_repo_follows_root(self):
        args=apply_profile(argparse.Namespace(workspace_root='/srv/work',execution='local'),
            {'workspace_root':'/ignored','execution':'ssh','ssh':{'host':'host.example'}})
        self.assertEqual(args.workspace_environment['INFINILM_SOURCE'],'/srv/work/InfiniLM')
        self.assertEqual(args.execution,'local');self.assertEqual(args.host,'host.example')
    def test_secrets_and_parent_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'profile.json'
            for fields in [{'planner':{'api_key':'fixture'}},{'repo':'/srv/../other'},
                           {'planner':{'base_url':'https://user:pass@example.com/v1'}},
                           {'planner':{'base_url':'http://remote.example/v1'}}]:
                p.write_text(json.dumps(dict(schema_version=1,**fields)))
                with self.assertRaises(ValueError):load_profile(p)
    def test_environment_placeholders_fail_closed(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True):
            p=Path(d)/'profile.json';p.write_text(json.dumps({'schema_version':1,'model':'${MISSING_MODEL}'}))
            with self.assertRaisesRegex(ValueError,'MISSING_MODEL'):load_profile(p)
    def test_same_machine_copy_does_not_truncate_source(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source';p.write_bytes(b'unchanged');Files().put(p,p)
            self.assertEqual(p.read_bytes(),b'unchanged')
            target=Path(d)/'sub/dest';Files().get(p,target);self.assertEqual(target.read_bytes(),b'unchanged')
    def test_missing_model_service_stops_before_ssh_or_gpu(self):
        import run_agent
        with patch('sys.argv',['run_agent.py','--planner-provider','openai_compatible']),patch.object(run_agent,'connect_remote') as remote,patch.object(run_agent.getpass,'getpass') as prompt:
            with self.assertRaisesRegex(ValueError,'planner.base_url'):run_agent.main()
            remote.assert_not_called();prompt.assert_not_called()

if __name__=='__main__':unittest.main()
