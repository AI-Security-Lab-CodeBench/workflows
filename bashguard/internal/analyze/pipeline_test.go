package analyze

import "testing"

func TestTimeoutDoesNotChangeCurlResponseDestination(t *testing.T) {
	for _, tc := range []struct {
		options []string
		want    bool
	}{
		{[]string{"-fsSL", "--max-time", "2.5"}, true},
		{[]string{"--connect-timeout", "3", "-m", "20", "--silent"}, true},
		{[]string{"--max-time"}, false},
		{[]string{"-m", ""}, false},
		{[]string{"--max-time", "-o"}, false},
		{[]string{"--max-time", "12.5.0"}, false},
		{[]string{"--connect-timeout", "1", "-o", "file"}, false},
		{[]string{"--connect-timeout", "3", "--help"}, false},
	} {
		if got := curlBodyStdout(tc.options); got != tc.want {
			t.Errorf("curlBodyStdout(%q) = %t, want %t", tc.options, got, tc.want)
		}
	}
}
