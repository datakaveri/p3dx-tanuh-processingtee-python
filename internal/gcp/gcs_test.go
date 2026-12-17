package gcp

import (
	"errors"
	"net/url"
	"strings"
	"testing"
)

func TestListPageURL(t *testing.T) {
	u, err := url.Parse(listPageURL("tanuh-datasets", "abc/x y+z/", "tok/1"))
	if err != nil {
		t.Fatal(err)
	}
	if u.Path != "/storage/v1/b/tanuh-datasets/o" {
		t.Errorf("path = %q", u.Path)
	}
	q := u.Query()
	if got := q.Get("prefix"); got != "abc/x y+z/" {
		t.Errorf("prefix = %q", got)
	}
	if got := q.Get("fields"); got != "items(name),nextPageToken" {
		t.Errorf("fields = %q", got)
	}
	if got := q.Get("pageToken"); got != "tok/1" {
		t.Errorf("pageToken = %q", got)
	}
	if strings.Contains(listPageURL("b", "p/", ""), "pageToken") {
		t.Error("empty page token should be omitted")
	}
}

func TestReadLimited(t *testing.T) {
	if raw, err := readLimited(strings.NewReader("12345"), 5); err != nil || string(raw) != "12345" {
		t.Errorf("at limit: %q, %v", raw, err)
	}
	if _, err := readLimited(strings.NewReader("123456"), 5); !errors.Is(err, errResponseTooLarge) {
		t.Errorf("over limit: err = %v, want errResponseTooLarge", err)
	}
}
