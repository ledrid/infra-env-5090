import argparse
import unittest
from unittest.mock import patch
import run_agent

@unittest.skipIf(run_agent.paramiko is None,'Optional SSH dependency is unavailable in local-only deployment')
class Login(unittest.TestCase):
    def setUp(self):
        self.args=argparse.Namespace(user='test-user',host='example.invalid',port=22)
    def test_interactive_failure_can_retry(self):
        connection=object()
        with patch.object(run_agent,'Remote',side_effect=[run_agent.paramiko.AuthenticationException(),connection]) as remote, patch.object(run_agent.getpass,'getpass',return_value='retry-fixture') as prompt:
            self.assertIs(run_agent.connect_remote(self.args,'initial-fixture',True),connection)
            self.assertEqual(remote.call_count,2)
            prompt.assert_called_once()
    def test_noninteractive_failure_does_not_prompt(self):
        with patch.object(run_agent,'Remote',side_effect=run_agent.paramiko.AuthenticationException()) as remote, patch.object(run_agent.getpass,'getpass') as prompt:
            with self.assertRaises(run_agent.SSHLoginError): run_agent.connect_remote(self.args,'fixture',False)
            self.assertEqual(remote.call_count,1)
            prompt.assert_not_called()
    def test_interactive_retries_are_bounded(self):
        with patch.object(run_agent,'Remote',side_effect=run_agent.paramiko.AuthenticationException()) as remote, patch.object(run_agent.getpass,'getpass',return_value='fixture'):
            with self.assertRaises(run_agent.SSHLoginError): run_agent.connect_remote(self.args,'fixture',True)
            self.assertEqual(remote.call_count,3)

if __name__=='__main__': unittest.main()
