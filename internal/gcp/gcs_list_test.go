package gcp

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"testing"
)

// fakeGCS answers metadata-token and GCS list requests in-process. Like real
// GCS it pages 1000 objects at a time and, unless the request sets "fields",
// returns full object metadata (~1.5 KB per object here).
type fakeGCS struct{ names []string }

func (f fakeGCS) RoundTrip(r *http.Request) (*http.Response, error) {
	if strings.HasSuffix(r.URL.Path, "/service-accounts/default/token") {
		return respond(`{"access_token":"test-token"}`), nil
	}
	q := r.URL.Query()
	start, _ := strconv.Atoi(q.Get("pageToken"))
	end := min(start+1000, len(f.names))
	type item map[string]string
	page := struct {
		Items         []item `json:"items"`
		NextPageToken string `json:"nextPageToken,omitempty"`
	}{}
	for _, n := range f.names[start:end] {
		if q.Get("fields") != "" {
			page.Items = append(page.Items, item{"name": n})
			continue
		}
		esc := url.PathEscape(n)
		page.Items = append(page.Items, item{
			"kind": "storage#object", "name": n, "bucket": "datasets",
			"id": "datasets/" + n + "/1765862400000000", "selfLink": "https://www.googleapis.com/storage/v1/b/datasets/o/" + esc,
			"mediaLink":   "https://storage.googleapis.com/download/storage/v1/b/datasets/o/" + esc + "?generation=1765862400000000&alt=media",
			"contentType": "application/octet-stream", "storageClass": "STANDARD", "size": "16777232",
			"md5Hash": "1B2M2Y8AsgTpgAmY7PhCfg==", "crc32c": "AAAAAA==", "etag": "CIDo8bGx/JADEAE=",
			"timeCreated": "2026-12-14T10:00:00.000Z", "updated": "2026-12-14T10:00:00.000Z",
			"timeStorageClassUpdated": "2026-12-14T10:00:00.000Z", "generation": "1765862400000000", "metageneration": "1",
			"timeFinalized": "2026-12-14T10:00:00.000Z", "componentCount": "3",
		})
	}
	if end < len(f.names) {
		page.NextPageToken = strconv.Itoa(end)
	}
	b, _ := json.Marshal(page)
	if q.Get("fields") == "" && start == 0 {
		lastFullPageBytes = len(b)
	}
	return respond(string(b)), nil
}

var lastFullPageBytes int

func respond(body string) *http.Response {
	return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(body))}
}

// A dataset big enough that one page of full metadata exceeds 1 MiB must
// still list completely (it used to fail with "unexpected end of JSON input").
func TestListObjectsLargeDataset(t *testing.T) {
	prefix := "8c0e4a52-5a8e-4b8f-9f3e-2f6d1c7b9a10/"
	var names []string
	for i := range 2500 {
		names = append(names, fmt.Sprintf("%sRetinal Fundus Screening/train/referable glaucoma/RFS_%05d.jpg", prefix, i))
	}
	fake := fakeGCS{names: names}
	oldDefault, oldAPI := http.DefaultTransport, apiClient.Transport
	http.DefaultTransport, apiClient.Transport = fake, fake
	t.Cleanup(func() { http.DefaultTransport, apiClient.Transport = oldDefault, oldAPI })

	_, _ = fake.RoundTrip(httptestGet(prefix))
	t.Logf("one page of full metadata: %d bytes (old cap 1048576)", lastFullPageBytes)
	got, err := ListObjects(context.Background(), "datasets", prefix)
	if err != nil {
		t.Fatalf("ListObjects: %v", err)
	}
	if len(got) != len(names) || got[0] != names[0] || got[len(got)-1] != names[len(names)-1] {
		t.Fatalf("listed %d objects, want %d", len(got), len(names))
	}
}

func httptestGet(prefix string) *http.Request {
	r, _ := http.NewRequest(http.MethodGet, "https://storage.googleapis.com/storage/v1/b/datasets/o?prefix="+url.QueryEscape(prefix), nil)
	return r
}
