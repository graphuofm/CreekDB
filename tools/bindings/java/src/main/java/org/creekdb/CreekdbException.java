package org.creekdb;

/** A failure reported by the database, with its message. */
public class CreekdbException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    public CreekdbException(String message) {
        super(message);
    }
}
