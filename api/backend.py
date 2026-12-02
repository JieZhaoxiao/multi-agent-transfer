"""Alibaba Cloud Model Studio transport; credentials come only from environment."""
import hashlib
import json
import os
import time

import requests

from .settings import BASE_URL, MODEL


class ChatBackend:
    def __init__(self, provider='qwen', model=MODEL):
        if provider != 'qwen':
            raise ValueError('This release uses Alibaba Cloud Model Studio')
        if model != MODEL:
            raise ValueError('The requested model differs from api/settings.py')
        self.provider, self.model = provider, model
        self.base_url = os.environ.get('DASHSCOPE_BASE_URL', BASE_URL).rstrip('/')
        self.key = os.environ.get('DASHSCOPE_API_KEY', '').strip()
        if not self.key:
            raise ValueError('Set the DASHSCOPE_API_KEY environment variable before running')
        self.backend = None

    def _http(self, path, body=None):
        response = requests.request('GET' if body is None else 'POST', self.base_url + path,
                                    headers={'Authorization': 'Bearer ' + self.key}, json=body, timeout=180)
        if not response.ok:
            # Do not include headers, URLs with credentials, or provider bodies in logs.
            message = 'Provider HTTP status ' + str(response.status_code)
            try:
                payload = response.json()
                code = payload.get('error', payload).get('code')
                if isinstance(code, str) and len(code) <= 64 and all(c.isalnum() or c in '_-.' for c in code):
                    message += ' (' + code + ')'
            except (ValueError, TypeError, AttributeError):
                pass
            error = RuntimeError(message)
            error.status_code = response.status_code
            raise error
        return response.json()

    def exchange(self, request):
        if request.get('operation') == 'identity':
            catalog = self._http('/models')
            meta = next((m for m in catalog.get('data', []) if m.get('id') == self.model), None)
            if meta is None:
                raise RuntimeError('Configured model is absent from the provider model catalog: ' + self.model)
            identity = hashlib.sha256(json.dumps(dict(base_url=self.base_url, model=meta), sort_keys=True).encode()).hexdigest()
            self.backend = dict(model=self.model, model_identity=identity, provider=self.base_url,
                                model_metadata=meta, state='ready', thinking='disabled', api_backend=True)
            return dict(ok=True, backend=self.backend)
        body = dict(model=self.model, messages=[dict(role='user', content=request['prompt'])],
                    temperature=float(request.get('temperature', 0.1)),
                    max_tokens=min(int(request.get('max_tokens', 128)), 512))
        body['enable_thinking'] = False
        errors = []
        for attempt in range(6):
            try:
                data = self._http('/chat/completions', body)
                choice = data['choices'][0]
                msg, usage = choice['message'], data.get('usage', {})
                text = msg.get('content')
                if not text or choice.get('finish_reason') == 'length':
                    raise ValueError('Empty or truncated provider answer')
                if data.get('model') != self.model:
                    raise ValueError('Unexpected provider model identifier')
                return dict(ok=True, text=text, model=data['model'],
                            model_identity=self.backend['model_identity'],
                            prompt_tokens=usage.get('prompt_tokens', 0), completion_tokens=usage.get('completion_tokens', 0),
                            request_id=data.get('id'), system_fingerprint=data.get('system_fingerprint'),
                            usage=usage, reasoning_present=bool(msg.get('reasoning_content')), attempts=attempt+1)
            except Exception as exc:
                errors.append(type(exc).__name__ + ': ' + str(exc).replace(self.key, '[redacted]'))
                if getattr(exc, 'status_code', None) in (400, 401, 402, 403, 404):
                    break
                if attempt < 5:
                    time.sleep(min(30, 2**attempt))
        return dict(ok=False, error='; '.join(errors))
