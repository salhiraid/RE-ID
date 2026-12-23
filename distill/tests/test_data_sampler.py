from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from distill import data
from distill.sampler import PKBatchSampler
from distill.tests.helpers import LABELS, NUM_CLASSES, make_fake_veri


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = make_fake_veri(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parse_skips_junk_zero_indexes_cams_and_sorts(self):
        items = data.parse_dir(self.root / "image_train")
        self.assertEqual(len(items), 6 * 3 * 2)  # junk file not counted
        self.assertTrue(all(p.name[0] != "-" for p, _, _ in items))
        self.assertEqual({c for _, _, c in items}, {0, 1, 2})
        self.assertEqual([p for p, _, _ in items], sorted(p for p, _, _ in items))
        self.assertEqual(items[0][1], 2)  # "0002_c001_..." -> int pid 2

    def test_parse_rejects_bad_name_and_empty_dir(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                data.parse_dir(td)
            Image.new("RGB", (8, 8)).save(Path(td) / "foo.jpg")
            with self.assertRaises(ValueError):
                data.parse_dir(td)

    def test_pid_relabel_is_fastreid_string_order(self):
        # FastReID: pids become "veri_<pid>" and are sorted as strings: veri_10 < veri_100 < veri_2 < veri_33 < veri_5 < veri_7
        self.assertEqual(data.train_pid_map([2, 10, 100, 33, 5, 7]), {10: 0, 100: 1, 2: 2, 33: 3, 5: 4, 7: 5})
        self.assertEqual(data.train_pid_map([1, 2, 3, 10]), {1: 0, 10: 1, 2: 2, 3: 3})  # numeric order would put 10 last
        self.assertEqual(data.train_pid_map([2, 2, 10]), {10: 0, 2: 1})

    def test_train_dataset_labels(self):
        ds = data.VeRiDataset(self.root, "train")
        self.assertEqual(ds.num_classes, NUM_CLASSES)
        self.assertEqual(ds.pid_map, LABELS)
        self.assertEqual(sorted(set(ds.labels)), list(range(NUM_CLASSES)))
        for pid, label in zip(ds.pids, ds.labels):
            self.assertEqual(label, LABELS[pid])

    def test_exclude_pids_before_relabel_train_only(self):
        ds = data.VeRiDataset(self.root, "train", exclude_pids=[2])
        self.assertNotIn(2, ds.pids)
        self.assertEqual(ds.pid_map, {10: 0, 100: 1, 33: 2, 5: 3, 7: 4})  # relabel computed after the drop
        self.assertEqual(ds.num_classes, 5)
        self.assertEqual(len(ds), 5 * 3 * 2)
        self.assertIn(2, data.VeRiDataset(self.root, "query", exclude_pids=[2]).pids)  # query / test untouched
        with self.assertRaises(ValueError):
            data.VeRiDataset(self.root, "train", exclude_pids=[2, 10, 100, 33, 5, 7])

    def test_check_label_count(self):
        ds = data.VeRiDataset(self.root, "train")
        data.check_label_count(ds, NUM_CLASSES)
        with self.assertRaises(ValueError) as ctx:
            data.check_label_count(ds, NUM_CLASSES - 1)
        msg = str(ctx.exception)
        for needle in (str(NUM_CLASSES), str(NUM_CLASSES - 1), "exclude_pids", "cut -d_ -f1 | sort -u | wc -l", "check_labels"):
            self.assertIn(needle, msg)

    def test_query_test_keep_raw_pids(self):
        q = data.VeRiDataset(self.root, "query")
        g = data.VeRiDataset(self.root, "test")
        self.assertIsNone(q.pid_map)
        self.assertEqual(sorted(set(q.labels)), [2, 5, 7, 900])
        self.assertEqual(len(g), 4 * 3 * 2)  # junk skipped
        with self.assertRaises(ValueError):
            data.VeRiDataset(self.root, "val")

    def test_item_and_eval_transform_equals_fastreid_to_batch(self):
        from encoders import fastreid

        ds = data.VeRiDataset(self.root, "train", data.build_transform(train=False))
        img, label, cam, path = ds[0]
        self.assertEqual((img.dtype, tuple(img.shape)), (torch.float32, (3, 256, 256)))
        self.assertEqual((label, cam), (ds.labels[0], ds.cams[0]))
        self.assertTrue(path.endswith(".jpg"))
        rgb = np.asarray(Image.open(path).convert("RGB"))
        ref = fastreid.to_batch([rgb[:, :, ::-1]])[0]  # to_batch takes BGR
        self.assertTrue(np.array_equal(img.numpy(), ref))

    def test_train_transform_range_shape_and_switches(self):
        img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (60, 40, 3), dtype=np.uint8))
        out = data.build_transform({"size": (64, 32)}, train=True)(img)
        self.assertEqual((out.dtype, tuple(out.shape)), (torch.float32, (3, 64, 32)))
        self.assertTrue(0 <= float(out.min()) and float(out.max()) <= 255 and float(out.max()) > 1.0)
        off = {"size": (64, 32), "flip_prob": 0, "pad": 0, "erase_prob": 0}
        self.assertTrue(torch.equal(data.build_transform(off, train=True)(img), data.build_transform(off, train=False)(img)))
        torch.manual_seed(0)
        erased = data.build_transform({**off, "erase_prob": 1.0}, train=True)(img)
        self.assertFalse(torch.equal(erased, data.build_transform(off, train=False)(img)))
        flipped = data.build_transform({**off, "flip_prob": 1.0}, train=True)(img)
        self.assertTrue(torch.equal(flipped, data.build_transform(off, train=False)(img).flip(-1)))
        cj = data.build_transform({**off, "color_jitter": {"prob": 1.0, "brightness": 0.5}}, train=True)(img)
        self.assertEqual(tuple(cj.shape), (3, 64, 32))
        with self.assertRaises(ValueError):
            data.build_transform({"sizee": 1})


class SamplerTests(unittest.TestCase):
    labels = [i // 6 for i in range(60)]  # 10 ids x 6 images

    def test_p_by_k_counts(self):
        s = PKBatchSampler(self.labels, p=4, k=3, seed=1)
        self.assertEqual(len(s), 60 // 12)
        batches = list(s)
        self.assertEqual(len(batches), len(s))
        for b in batches:
            counts = np.bincount([self.labels[i] for i in b], minlength=10)
            self.assertEqual(len(b), 12)
            self.assertEqual(sorted(counts[counts > 0]), [3] * 4)  # 4 ids, 3 each
            self.assertEqual(len(set(b)), 12)  # ids with >= K images: no repeated image

    def test_deterministic_per_epoch(self):
        a, b = PKBatchSampler(self.labels, 4, 3, seed=7), PKBatchSampler(self.labels, 4, 3, seed=7)
        self.assertEqual(list(a), list(b))
        self.assertEqual(list(a), list(a))  # iterating twice, same epoch: same batches
        first = list(a)
        a.set_epoch(1)
        self.assertNotEqual(list(a), first)
        b.set_epoch(1)
        self.assertEqual(list(a), list(b))
        self.assertNotEqual(list(PKBatchSampler(self.labels, 4, 3, seed=8)), first)

    def test_id_with_fewer_than_k_images(self):
        labels = [0] + [1] * 2 + [2] * 5 + [3] * 5
        s = PKBatchSampler(labels, p=4, k=4, seed=0, batches_per_epoch=3)
        for b in s:
            self.assertEqual(len(b), 16)
            self.assertEqual(sorted(set(labels[i] for i in b)), [0, 1, 2, 3])
            self.assertEqual(sum(labels[i] == 0 for i in b), 4)  # the single image, 4 times (with replacement)
            self.assertEqual({i for i in b if labels[i] == 0}, {0})

    def test_every_id_appears_over_an_epoch_and_errors(self):
        s = PKBatchSampler(self.labels, p=3, k=2, seed=0, batches_per_epoch=10)
        seen = {self.labels[i] for b in s for i in b}
        self.assertEqual(seen, set(range(10)))
        with self.assertRaises(ValueError):
            PKBatchSampler(self.labels, p=11, k=2)

    def test_works_as_batch_sampler(self):
        from torch.utils.data import DataLoader, TensorDataset

        xs = TensorDataset(torch.arange(60), torch.tensor(self.labels))
        for x, y in DataLoader(xs, batch_sampler=PKBatchSampler(self.labels, 4, 3)):
            self.assertEqual(len(x), 12)
            self.assertEqual(len(set(y.tolist())), 4)


class LabelOrderTests(unittest.TestCase):
    pids = [2, 10, 100, 33, 5, 7]

    def test_string_and_numeric_relabel_hand_checked(self):
        self.assertEqual(data.train_pid_map(self.pids), {10: 0, 100: 1, 2: 2, 33: 3, 5: 4, 7: 5})  # veri_10 < veri_100 < veri_2 < veri_33 ...
        self.assertEqual(data.train_pid_map(self.pids, "string"), data.train_pid_map(self.pids))
        self.assertEqual(data.train_pid_map(self.pids, "numeric"), {2: 0, 5: 1, 7: 2, 10: 3, 33: 4, 100: 5})
        with self.assertRaises(ValueError):
            data.train_pid_map(self.pids, "alphabetical")

    def test_dataset_label_order_and_exclude(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_fake_veri(td)
            ds = data.VeRiDataset(root, "train", label_order="numeric", exclude_pids=[33])
            self.assertEqual(ds.pid_map, {2: 0, 5: 1, 7: 2, 10: 3, 100: 4})  # relabel AFTER the exclusion
            self.assertEqual(ds.num_classes, 5)
            self.assertEqual([ds.labels[i] for i in range(len(ds)) if ds.pids[i] == 100][0], 4)
            q = data.VeRiDataset(root, "query", label_order="numeric")
            self.assertEqual(q.labels, q.pids)  # query / test keep the raw pids
            with self.assertRaises(ValueError) as ctx:
                data.check_label_count(data.VeRiDataset(root, "train"), 5)
            self.assertIn("label_order", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
