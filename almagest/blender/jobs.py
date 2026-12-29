# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a core function in a worker thread. The function must never touch bpy."""

import threading

from ..core import Cancelled


class Job:
    def __init__(self, function):
        """``function(progress, cancelled)`` runs in the thread."""
        self.fraction, self.text = 0.0, ""
        self.result = self.error = None
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(function,), daemon=True)
        self._thread.start()

    def _run(self, function):
        try:
            self.result = function(self._progress, self._cancel.is_set)
        except BaseException as e:      # handed to the main thread
            self.error = e

    def _progress(self, fraction, text):
        self.fraction, self.text = fraction, text

    def cancel(self):
        self._cancel.set()

    @property
    def running(self):
        return self._thread.is_alive()

    @property
    def cancelled(self):
        return self._cancel.is_set() or isinstance(self.error, Cancelled)
