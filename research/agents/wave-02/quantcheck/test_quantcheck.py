import inspect
import math
import struct
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

try:
    import quantcheck as q
except ModuleNotFoundError as exc:
    if exc.name != 'quantcheck':
        raise
    q = None


class QuantcheckTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(q, 'paired sampler not implemented')

    def test_manifest_has_exact_gguf_row_geometry_and_requests(self):
        groups = q.plan()
        self.assertEqual(len(groups), 4)
        a, b, c = groups[0]
        self.assertEqual((a['layer'], a['expert'], a['row0'], a['rows']), (5, 7, 128, 32))
        self.assertEqual((a['row_bytes'], b['row_bytes']), (450, 594))
        self.assertEqual(a['start'], 15335190592 + (7*5120+128)*450)
        self.assertEqual(b['start'], 15538352224 + (7*5120+128)*594)
        self.assertEqual(c['start']-b['start'], 5120*594)
        self.assertEqual(sum(t['bytes'] for g in groups for t in g), 212040)

    def test_mirror_gate_rejects_invalid_response_without_consuming_body(self):
        req = {'start': 7, 'end': 9, 'size': 40, 'bytes': 3}
        class Response:
            def __init__(self, status, headers, body=b'abc'):
                self.status_code, self.headers, self.raw = status, headers, BytesIO(body)
        for response in (Response(200, {}), Response(302, {'Location': 'https://elsewhere.example/x'}),
                         Response(206, {'Content-Range': 'bytes 8-10/40'}),
                         Response(206, {'Content-Range': 'bytes 7-9/41'}),
                         Response(206, {'Content-Range': 'bytes 7-9/40', 'Content-Length': '4'}),
                         Response(206, {'Content-Range': 'bytes 7-9/40', 'Content-Encoding': 'gzip'})):
            with self.subTest(headers=response.headers), self.assertRaises(ValueError):
                q.read_range(response, req)
            self.assertEqual(response.raw.tell(), 0)
        with self.assertRaises(ValueError):
            q.read_range(Response(206, {'Content-Range': 'bytes 7-9/40'}, b'ab'), req)
        response = Response(206, {'Content-Range': 'bytes 7-9/40'}, b'abcdef')
        self.assertEqual(q.read_range(response, req), b'abc')
        self.assertEqual(response.raw.tell(), 3)

    def test_redirect_preserves_range_without_recording_signed_url(self):
        spec = q.plan()[0][0]
        expected = f"bytes={spec['start']}-{spec['end']}"
        allowed = 'https://cas-bridge.xethub.hf.co/signed?Signature=fake-value'
        class Response:
            def __init__(self, url, status, headers, body, range_header):
                self.url, self.status_code, self.headers, self.raw = url, status, headers, BytesIO(body)
                self.history = []
                self.request = type('PreparedRequest', (), {'headers': {'Range': range_header}})()
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        class Session:
            def __init__(self, loc):
                self.loc, self.seen = loc, []
            def get(self, url, *, headers, stream, allow_redirects, timeout):
                assert stream and not allow_redirects and headers['Range'] == expected
                if not self.seen:
                    assert url == spec['url']
                    response = Response(url, 302, {'Location': self.loc}, b'unread redirect body', expected)
                else:
                    assert url == allowed
                    response = Response(url, 206, {'Content-Range': f"bytes {spec['start']}-{spec['end']}/{spec['size']}"},
                                        bytes(spec['bytes']), expected)
                self.seen.append(response)
                return response
        rec = {'range': expected}
        self.assertTrue(hasattr(q, 'request_range'), 'authorized redirect path not implemented')
        allowed_session = Session(allowed)
        self.assertEqual(q.request_range(allowed_session, spec, rec), bytes(spec['bytes']))
        self.assertEqual([r.raw.tell() for r in allowed_session.seen], [0, spec['bytes']])
        self.assertEqual([h['status'] for h in rec['hops']], [302, 206])
        self.assertNotIn('fake-value', repr(rec))
        for url in ('http://cas-bridge.xethub.hf.co/signed', 'https://cas-bridge.xethub.hf.co.example/signed',
                    'https://user:pass@cas-bridge.xethub.hf.co/signed'):
            rejected_session = Session(url)
            with self.subTest(url=url), self.assertRaises(ValueError):
                q.request_range(rejected_session, spec, {'range': expected})
            self.assertEqual([r.raw.tell() for r in rejected_session.seen], [0])

    def test_resume_reuses_verified_payload_with_no_new_read_budget(self):
        self.assertIn('resume', inspect.signature(q.fetch).parameters)
        spec = q.plan()[0][0]
        blob = bytes(spec['bytes'])
        rec = {'file': spec['file'], 'url': spec['url'], 'range': f"bytes={spec['start']}-{spec['end']}",
               'status': 206, 'state': 'ok', 'consumed_bytes': len(blob), 'reserved_bytes': len(blob), 'sha256': q.sha(blob)}
        audit = {'reserved_read_bytes': len(blob), 'requests': [rec]}
        with TemporaryDirectory(dir=q.HERE) as tmp:
            source, dst = Path(tmp)/'source', Path(tmp)/'dst'
            source.mkdir()
            dst.mkdir()
            (source/spec['file']).write_bytes(blob)
            fetched = q.fetch([[spec]], dst, resume=(source, audit))
            self.assertEqual((dst/spec['file']).read_bytes(), blob)
            self.assertEqual(fetched['new_reserved_read_bytes'], 0)
            self.assertEqual(fetched['campaign_reserved_read_bytes'], len(blob))
            self.assertEqual(fetched['requests'][0]['reused_from'], 'source')

    def test_iq1_delta_and_iq2_parity(self):
        lut1, lut2, signs = q.tables()
        a = bytearray(50)
        struct.pack_into('<e', a, 0, 1)
        struct.pack_into('<H', a, 34, 0xB000)
        x = q.decode(bytes(a), 'u', 1, 256, (lut1, lut2, signs))
        np.testing.assert_array_equal(x[0, :32], np.full(32, -7.875))
        np.testing.assert_array_equal(x[0, 32:], np.full(224, -0.875))
        b = bytearray(66)
        struct.pack_into('<e', b, 0, 1)
        struct.pack_into('<I', b, 6, 0x20000001)
        expected = [(-5 if i in (0, 7) else 5) if i < 32 else 1 for i in range(256)]
        np.testing.assert_array_equal(q.decode(bytes(b), 'm', 1, 256, (lut1, lut2, signs))[0], expected)
        with self.assertRaises(ValueError):
            q.decode(bytes(b[:-1]), 'm', 1, 256, (lut1, lut2, signs))

    def test_offline_paired_pipeline_detects_both_wrong_alignments(self):
        group = q.plan()[0]
        with TemporaryDirectory(dir=q.HERE) as tmp:
            dst = Path(tmp)
            records = []
            for spec in group:
                if spec['version'] == 'u':
                    blocks = [struct.pack('<e', sign*8) + bytes(48) for sign in (1, -1)]
                else:
                    neg_meta = struct.pack('<I', 0x0fffffff)
                    signs = (-1, 1) if spec['role'] == 'm_wrong_expert' else (1, -1)
                    blocks = [struct.pack('<e', sign*7) + (bytes(4)+neg_meta)*8 for sign in signs]
                blob = b''.join(blocks[i % 2]*9 for i in range(spec['rows']))
                (dst/spec['file']).write_bytes(blob)
                records.append({'file': spec['file'], 'state': 'ok', 'sha256': q.sha(blob)})
            result, arrays = q.analysis([group], dst, {'requests': records})
        comparisons = result[0]['controls']
        self.assertEqual(arrays['L05_E007_output_u'].shape, (128, 32))
        self.assertEqual(comparisons['matched']['outputs']['relative_rms_symmetric'], 0.0)
        for kind in ('row_plus_1', 'wrong_expert'):
            self.assertAlmostEqual(comparisons[kind]['weights']['cosine_median'], -1.0)
            self.assertAlmostEqual(comparisons[kind]['outputs']['relative_rms_symmetric'], 2.0)

    def test_symmetric_distance_and_identical_rows(self):
        a = np.array([[1., 0.], [0., 1.]])
        b = a[::-1]
        self.assertEqual(q.metrics(a, a)['relative_rms_symmetric'], 0)
        self.assertAlmostEqual(q.metrics(a, b)['relative_rms_symmetric'], math.sqrt(2))
        self.assertEqual(q.metrics(a, b)['cosine_median'], 0)
        self.assertEqual(q.metrics(a, b)['relative_rms_symmetric'], q.metrics(b, a)['relative_rms_symmetric'])


if __name__ == '__main__':
    unittest.main()
