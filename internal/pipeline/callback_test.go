package pipeline

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// The buffer serves a self-signed certificate (like httptest's TLS server):
// the default callback client refuses it, the opt-in insecure one accepts it.
func TestCallbackClientSelfSignedBuffer(t *testing.T) {
	buffer := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer buffer.Close()

	if _, err := callbackClient(5*time.Second, false).Post(buffer.URL+"/complete", "application/json", nil); err == nil ||
		!strings.Contains(err.Error(), "certificate") {
		t.Fatalf("default client: err = %v, want a certificate verification error", err)
	}

	resp, err := callbackClient(5*time.Second, true).Post(buffer.URL+"/complete", "application/json", nil)
	if err != nil {
		t.Fatalf("insecure client: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("insecure client: status %d", resp.StatusCode)
	}
}
