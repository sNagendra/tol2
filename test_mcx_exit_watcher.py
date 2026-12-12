"""Tests for the exit-order watcher in mcx_tracker.py.

Run from the tol2 directory:
    python3 -m unittest -v test_mcx_exit_watcher
"""
import unittest
from types import SimpleNamespace
from unittest import mock

import mcx_tracker


def make_kite(status='OPEN', ltp=100.0, ltp_error=None, modify_error=None, history_error=None):
    kite = mock.MagicMock()
    kite.VARIETY_REGULAR = 'regular'
    kite.TRANSACTION_TYPE_SELL = 'SELL'
    kite.TRANSACTION_TYPE_BUY = 'BUY'
    kite.ORDER_TYPE_LIMIT = 'LIMIT'
    if history_error:
        kite.order_history.side_effect = history_error
    else:
        kite.order_history.return_value = [{'status': status}]
    if ltp_error:
        kite.ltp.side_effect = ltp_error
    else:
        kite.ltp.return_value = {'NFO:NIFTY1': {'last_price': ltp}}
    if modify_error:
        kite.modify_order.side_effect = modify_error
    return kite


class ExitWatcherTest(unittest.TestCase):

    def setUp(self):
        mcx_tracker._exit_orders.clear()
        mcx_tracker._running = True
        self.log = []
        patches = [
            mock.patch.object(mcx_tracker, 'p', side_effect=self.log.append),
            # one loop cycle: the first sleep stops the loop after its body has run once
            mock.patch.object(mcx_tracker.time, 'sleep',
                              side_effect=lambda _s: setattr(mcx_tracker, '_running', False)),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(mcx_tracker._exit_orders.clear)
        self.addCleanup(setattr, mcx_tracker, '_running', True)

    def add_order(self, order_id, price, symbol='NIFTY1', exchange='NFO'):
        mcx_tracker._exit_orders[order_id] = {
            'label': f'p1 {symbol}', 'symbol': symbol, 'exchange': exchange, 'price': price}

    def run_one_cycle(self, kite):
        mcx_tracker._running = True   # the fake sleep clears it; reset for each cycle (subtests too)
        mcx_tracker.watch_exit_orders(kite)

    # ── modify rule ──────────────────────────────────────────────────────────────

    def test_modifies_price_to_ltp_when_ltp_below_limit(self):
        kite = make_kite(status='OPEN', ltp=100.0)
        self.add_order('A1', price=110.0)

        self.run_one_cycle(kite)

        kite.modify_order.assert_called_once_with(variety='regular', order_id='A1', price=100.0)
        self.assertEqual(mcx_tracker._exit_orders['A1']['price'], 100.0)
        self.assertTrue(any(line.startswith('MODIFY') for line in self.log))

    def test_no_modify_when_ltp_equal_to_limit(self):
        kite = make_kite(status='OPEN', ltp=110.0)
        self.add_order('A1', price=110.0)

        self.run_one_cycle(kite)

        kite.modify_order.assert_not_called()
        self.assertEqual(mcx_tracker._exit_orders['A1']['price'], 110.0)

    def test_no_modify_when_ltp_above_limit(self):
        kite = make_kite(status='OPEN', ltp=120.0)
        self.add_order('A1', price=110.0)

        self.run_one_cycle(kite)

        kite.modify_order.assert_not_called()
        self.assertEqual(mcx_tracker._exit_orders['A1']['price'], 110.0)

    def test_zero_ltp_is_never_applied(self):
        kite = make_kite(status='OPEN', ltp=0.0)
        self.add_order('A1', price=110.0)

        self.run_one_cycle(kite)

        kite.modify_order.assert_not_called()
        self.assertEqual(mcx_tracker._exit_orders['A1']['price'], 110.0)

    # ── lifecycle ────────────────────────────────────────────────────────────────

    def test_terminal_status_removes_order_without_quoting_or_modifying(self):
        for status in ('COMPLETE', 'CANCELLED', 'REJECTED'):
            with self.subTest(status=status):
                mcx_tracker._exit_orders.clear()
                self.log.clear()
                kite = make_kite(status=status, ltp=50.0)
                self.add_order('A1', price=110.0)

                self.run_one_cycle(kite)

                self.assertNotIn('A1', mcx_tracker._exit_orders)
                kite.ltp.assert_not_called()
                kite.modify_order.assert_not_called()
                self.assertTrue(any(f'{status}' in line for line in self.log))

    def test_pending_statuses_keep_order_and_still_modify(self):
        for status in ('OPEN PENDING', 'MODIFY PENDING', 'TRIGGER PENDING', 'OPEN'):
            with self.subTest(status=status):
                mcx_tracker._exit_orders.clear()
                kite = make_kite(status=status, ltp=100.0)
                self.add_order('A1', price=110.0)

                self.run_one_cycle(kite)

                self.assertIn('A1', mcx_tracker._exit_orders)
                kite.modify_order.assert_called_once_with(variety='regular', order_id='A1', price=100.0)

    def test_no_orders_means_no_api_calls(self):
        kite = make_kite()

        self.run_one_cycle(kite)

        kite.order_history.assert_not_called()
        kite.ltp.assert_not_called()
        kite.modify_order.assert_not_called()

    # ── error handling ───────────────────────────────────────────────────────────

    def test_ltp_error_skips_modify_and_keeps_order(self):
        kite = make_kite(status='OPEN', ltp_error=RuntimeError('quote limit'))
        self.add_order('A1', price=110.0)

        self.run_one_cycle(kite)

        kite.modify_order.assert_not_called()
        self.assertEqual(mcx_tracker._exit_orders['A1']['price'], 110.0)
        self.assertTrue(any('LTP ERR' in line for line in self.log))

    def test_modify_error_keeps_old_price(self):
        kite = make_kite(status='OPEN', ltp=100.0, modify_error=RuntimeError('order filled'))
        self.add_order('A1', price=110.0)

        self.run_one_cycle(kite)

        self.assertEqual(mcx_tracker._exit_orders['A1']['price'], 110.0)
        self.assertTrue(any('MODIFY ERR' in line for line in self.log))

    def test_order_history_error_keeps_order_and_skips_it(self):
        kite = make_kite(history_error=RuntimeError('network'))
        self.add_order('A1', price=110.0)

        self.run_one_cycle(kite)

        self.assertIn('A1', mcx_tracker._exit_orders)
        kite.modify_order.assert_not_called()
        self.assertTrue(any('EXIT ERR' in line for line in self.log))

    # ── several orders ───────────────────────────────────────────────────────────

    def test_multiple_orders_use_one_ltp_call_and_each_modifies_independently(self):
        kite = mock.MagicMock()
        kite.VARIETY_REGULAR = 'regular'
        kite.order_history.return_value = [{'status': 'OPEN'}]
        kite.ltp.return_value = {
            'NFO:NIFTY1': {'last_price': 100.0},   # below limit -> modify
            'NFO:NIFTY2': {'last_price': 200.0},   # above limit -> no modify
        }
        self.add_order('A1', price=110.0, symbol='NIFTY1')
        self.add_order('A2', price=150.0, symbol='NIFTY2')

        self.run_one_cycle(kite)

        kite.ltp.assert_called_once()
        self.assertEqual(sorted(kite.ltp.call_args[0][0]), ['NFO:NIFTY1', 'NFO:NIFTY2'])
        kite.modify_order.assert_called_once_with(variety='regular', order_id='A1', price=100.0)
        self.assertEqual(mcx_tracker._exit_orders['A2']['price'], 150.0)


class PlaceExitOrderTest(unittest.TestCase):

    def setUp(self):
        mcx_tracker._exit_orders.clear()
        self.addCleanup(mcx_tracker._exit_orders.clear)
        patch = mock.patch.object(mcx_tracker, 'p')
        patch.start()
        self.addCleanup(patch.stop)

    def make_trade(self, qty):
        return SimpleNamespace(label='p1 NIFTY1', symbol='NIFTY1', exchange='NFO',
                               qty=qty, product='NRML', last_ltp=110.0)

    def make_kite(self):
        kite = mock.MagicMock()
        kite.VARIETY_REGULAR = 'regular'
        kite.TRANSACTION_TYPE_SELL = 'SELL'
        kite.TRANSACTION_TYPE_BUY = 'BUY'
        kite.ORDER_TYPE_LIMIT = 'LIMIT'
        kite.place_order.return_value = 'ORD1'
        return kite

    def test_long_exit_is_registered_for_watching(self):
        kite = self.make_kite()

        mcx_tracker.place_exit_order(kite, self.make_trade(qty=5))

        kite.place_order.assert_called_once()
        self.assertEqual(kite.place_order.call_args.kwargs['transaction_type'], 'SELL')
        self.assertEqual(mcx_tracker._exit_orders['ORD1']['price'], 110.0)
        self.assertEqual(mcx_tracker._exit_orders['ORD1']['symbol'], 'NIFTY1')

    def test_short_exit_is_not_registered(self):
        kite = self.make_kite()

        mcx_tracker.place_exit_order(kite, self.make_trade(qty=-5))

        self.assertEqual(kite.place_order.call_args.kwargs['transaction_type'], 'BUY')
        self.assertNotIn('ORD1', mcx_tracker._exit_orders)

    def test_failed_placement_registers_nothing(self):
        kite = self.make_kite()
        kite.place_order.side_effect = RuntimeError('margin')

        mcx_tracker.place_exit_order(kite, self.make_trade(qty=5))

        self.assertEqual(mcx_tracker._exit_orders, {})


if __name__ == '__main__':
    unittest.main()
