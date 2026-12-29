# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a core function in a worker thread. The function must never touch bpy."""

import threading
import traceback

import bpy

from ..core import AlmagestError, Cancelled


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


class JobOperator:
    """Mixin: run a job in the background when started from the interface.

    The subclass sets ``interactive`` in its dialog and implements
    ``build(context, result)``, which creates the Blender data in the main thread.
    """
    interactive = False
    _job = _timer = None

    def discard(self, result):
        """Remove what a finished job left on disk."""

    def run_job(self, context, work):
        if not self.interactive:        # scripts and Adjust Last Operation wait for the result
            try:
                result = work(lambda f, t: None, lambda: False)
            except (AlmagestError, OSError, ValueError, MemoryError) as e:
                self.report({"ERROR"}, str(e) or type(e).__name__)
                return {"CANCELLED"}
            return self._create(context, result)
        self.interactive = False
        self._job = Job(work)
        wm = context.window_manager
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(0.1, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _create(self, context, result):
        done = False
        try:
            answer = self.build(context, result)
            done = answer == {"FINISHED"}
            return answer
        finally:
            if not done:
                self.discard(result)

    def modal(self, context, event):
        job = self._job
        if event.type == "ESC" and event.value == "PRESS" and job.running:
            job.cancel()
            context.workspace.status_text_set("Almagest: cancelling")
            return {"RUNNING_MODAL"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if job.running:
            context.window_manager.progress_update(int(job.fraction * 100))
            if not job.cancelled:
                context.workspace.status_text_set(f"Almagest: {job.text} {job.fraction:.0%}   Esc: Cancel")
            return {"RUNNING_MODAL"}
        self._finish(context)
        if job.cancelled:
            if job.result is not None:
                self.discard(job.result)
            self.report({"INFO"}, "Import cancelled. Nothing was added.")
            return {"CANCELLED"}
        if job.error:
            if not isinstance(job.error, (AlmagestError, OSError)):
                traceback.print_exception(job.error)
            self.report({"ERROR"}, str(job.error) or type(job.error).__name__)
            return {"CANCELLED"}
        result = self._create(context, job.result)
        if result == {"FINISHED"}:
            bpy.ops.almagest.show_report("INVOKE_DEFAULT")
        return result

    def cancel(self, context):
        if self._job:
            self._job.cancel()
            self._finish(context)

    def _finish(self, context):
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
            context.window_manager.progress_end()
            context.workspace.status_text_set(None)
